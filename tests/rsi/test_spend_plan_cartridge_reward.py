"""Real-seam unit tests for SpendLedger, deterministic RunPlan, zero-weight preview,
Prefix-Embedding Context Cartridge, and Fast Frozen-Head Mixed Reward Specialist.

Strictly zero PyTorch imports (runs fast and cleanly on macOS without loading any weights).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import safetensors.numpy as st_np
import yaml

from actuator.adapters.specialist import (
    CARTRIDGE_KIND,
    ContractMismatch,
    IntegrityError,
    load_cartridge_prefix,
    open_reward_head,
    run_specialist_recipe,
)
from actuator.adapters.specialist.cartridge import (
    CARTRIDGE_CONFIG_FILENAME,
    CARTRIDGE_EVAL_FILENAME,
    CARTRIDGE_SUPPORTED_OUTPUTS,
    CARTRIDGE_WEIGHTS_FILENAME,
    evaluate_cartridge_ship_gate,
    normalize_cartridge_rows,
    top_k_kl_from_logits,
    verify_cartridge_bundle,
    write_cartridge_bundle_manifest,
)
from actuator.adapters.specialist.reward_head import (
    evaluate_reward_ship_gate,
    normalize_reward_rows,
    run_reward_head_recipe,
)
from actuator.audit.spend import (
    ModelPrice,
    SpendLedger,
    SpendLimitExceededError,
    UnknownPriceError,
    use_spend_ledger,
)
from actuator.data import cli as data_cli
from actuator.data.corpus import inspect_corpus, preview_rows, pull_trace_corpus
from actuator.probes.group_judge import GroupJudge, group_judge_reward
from actuator.probes.judge import LLMJudge, judge_reward
from actuator.recipes.hardware import Machine
from actuator.recipes.plan import compute_auto_lr, plan_recipe

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. SpendLedger & Paid Judge Enforcement
# ---------------------------------------------------------------------------


def test_spend_ledger_pre_call_refusal_and_mid_run_abort() -> None:
    # gpt-4o: $2.50 / 1M input, $10.00 / 1M output -> 100k in + 50k out = $0.25 + $0.50 = $0.75
    ledger = SpendLedger(max_cost_usd=1.00)
    cost1 = ledger.reserve_and_record("gpt-4o", input_tokens=100_000, output_tokens=50_000)
    assert math.isclose(cost1, 0.75, rel_tol=1e-6)
    assert not ledger.stopped_budget

    # Second identical call would project $1.50 > $1.00 -> refused BEFORE committing
    with pytest.raises(SpendLimitExceededError) as exc_info:
        ledger.reserve_and_record("gpt-4o", input_tokens=100_000, output_tokens=50_000)
    assert exc_info.value.code == "spend_limit_exceeded"
    assert ledger.stopped_budget is True
    snap = ledger.snapshot()
    assert snap["calls"] == 1
    assert math.isclose(snap["api_usd"], 0.75, rel_tol=1e-6)
    assert math.isclose(snap["total_usd"], 0.75, rel_tol=1e-6)
    assert snap["stopped_budget"] is True


def test_spend_ledger_fails_closed_on_unknown_model_and_gpu_rate() -> None:
    ledger = SpendLedger(max_cost_usd=5.00)
    with pytest.raises(UnknownPriceError) as exc_info:
        ledger.reserve_and_record("unknown-proprietary-model-x", input_tokens=1000, output_tokens=100)
    assert exc_info.value.code == "unknown_price"
    assert ledger.snapshot()["calls"] == 0

    with pytest.raises(UnknownPriceError):
        ledger.record_gpu_seconds(120.0)

    # Supplying explicit pricing unblocks both cleanly
    priced = SpendLedger(
        max_cost_usd=5.00,
        price_table={"unknown-proprietary-model-x": ModelPrice(1.0, 2.0)},
        gpu_hourly_usd=3.60,
    )
    api_c = priced.reserve_and_record("unknown-proprietary-model-x", 500_000, 250_000)
    gpu_c = priced.record_gpu_seconds(1800.0)
    assert math.isclose(api_c, 1.0, rel_tol=1e-6)
    assert math.isclose(gpu_c, 1.8, rel_tol=1e-6)
    assert math.isclose(priced.total_usd, 2.8, rel_tol=1e-6)


def test_spend_ledger_thread_safe_concurrent_reservations() -> None:
    # Each reservation reserves $0.40 -> cap $1.00 must allow at most 2 concurrent reservations!
    ledger = SpendLedger(
        max_cost_usd=1.00,
        price_table={"test-paid": ModelPrice(1.0, 1.0)},
    )
    successes = 0
    refusals = 0
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def _worker() -> None:
        nonlocal successes, refusals
        barrier.wait()
        try:
            res = ledger.reserve("test-paid", max_input_tokens=200_000, max_output_tokens=200_000)
            with lock:
                successes += 1
            ledger.settle(res, actual_input_tokens=200_000, actual_output_tokens=200_000)
        except SpendLimitExceededError:
            with lock:
                refusals += 1

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert successes == 2
    assert refusals == 4
    assert ledger.total_usd <= 1.00 + 1e-9
    assert ledger.stopped_budget is True


def test_spend_ledger_persistence(tmp_path: Path) -> None:
    ledger = SpendLedger(max_cost_usd=2.0, gpu_hourly_usd=1.80)
    ledger.reserve_and_record("gpt-4o-mini", 1_000_000, 500_000)
    ledger.record_gpu_seconds(600.0)
    out = ledger.write_json(tmp_path / "spend.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["schema"] == "actuator.spend/v1"
    assert loaded["calls"] == 1
    assert math.isclose(loaded["api_usd"], 0.45, rel_tol=1e-5)
    assert math.isclose(loaded["gpu_usd"], 0.30, rel_tol=1e-5)
    assert math.isclose(loaded["total_usd"], 0.75, rel_tol=1e-5)
    assert loaded["stopped_budget"] is False


def test_llm_judge_enforces_pre_call_cap_and_unknown_price() -> None:
    calls = 0

    def fake_transport(url: str, payload: Any, headers: Any, timeout: float) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "choices": [{"message": {"content": '{"score": 0.9, "reason": "good"}'}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
        }

    # Pre-call refusal: tiny cap blocks BEFORE transport fires (calls == 0!)
    tiny_ledger = SpendLedger(max_cost_usd=0.000001)
    judge = LLMJudge.from_spec(
        "judge:gpt-4o?max_tokens=256", transport=fake_transport, spend_ledger=tiny_ledger
    )
    with pytest.raises(SpendLimitExceededError):
        judge.grade_batch_sync(["p1"], ["c1"])
    assert calls == 0
    assert tiny_ledger.stopped_budget is True

    # Unknown paid model fails closed BEFORE transport fires
    unknown_ledger = SpendLedger(max_cost_usd=1.00)
    unknown_judge = LLMJudge.from_spec(
        "judge:mystery-paid-llm?max_tokens=64",
        transport=fake_transport,
        spend_ledger=unknown_ledger,
    )
    with pytest.raises(UnknownPriceError):
        unknown_judge.grade_batch_sync(["p1"], ["c1"])
    assert calls == 0

    # Local ollama endpoint costs $0 and runs freely under tight cap
    local_judge = LLMJudge.from_spec(
        "judge:ollama/qwen3:8b", transport=fake_transport, spend_ledger=tiny_ledger
    )
    local_res = local_judge.grade_batch_sync(["p1"], ["c1"])
    assert len(local_res) == 1 and local_res[0].score == pytest.approx(0.9)
    assert calls == 1

    # ContextVar propagation via judge_reward + mid-run abort after 1 paid call
    # gpt-4o max_tokens=256 worst case ~ $0.0028; cap $0.004 allows 1 call (sequential) and blocks 2nd
    calls = 0
    mid_ledger = SpendLedger(max_cost_usd=0.0045)
    reward_fn = judge_reward("judge:gpt-4o?max_tokens=256&max_concurrency=1", transport=fake_transport)
    with use_spend_ledger(mid_ledger):
        scores = reward_fn(["c1"], prompts=["p1"])
        assert scores == [pytest.approx(0.9)]
        assert calls == 1
        assert mid_ledger.api_usd > 0.0

    # Also verify ContextVar works inside an already-running asyncio event loop
    async def _inside_loop() -> list[float | None]:
        loop_ledger = SpendLedger(max_cost_usd=0.000001)
        fn = judge_reward("judge:gpt-4o?max_tokens=256", transport=fake_transport)
        with use_spend_ledger(loop_ledger):
            return fn(["c1"], prompts=["p1"])

    with pytest.raises(SpendLimitExceededError):
        asyncio.run(_inside_loop())


def test_group_judge_enforces_spend_ledger_and_unknown_price() -> None:
    calls = 0

    def fake_transport(url: str, payload: Any, headers: Any, timeout: float) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "choices": [{"message": {"content": '{"scores": [0.8, 0.3], "reason": "ok"}'}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340},
        }

    # Pre-call refusal on GroupJudge
    tiny = SpendLedger(max_cost_usd=0.000001)
    gj = GroupJudge.from_spec(
        "judge:group:gpt-4o?permutations=2&max_tokens=256",
        transport=fake_transport,
        spend_ledger=tiny,
    )
    with pytest.raises(SpendLimitExceededError):
        gj.grade_group_sync(prompt="p", completions=["a", "b"])
    assert calls == 0

    # Fail-closed on unknown model
    unk = SpendLedger(max_cost_usd=5.0)
    gj_unk = group_judge_reward(
        "judge:group:unlisted-paid-model?permutations=2",
        transport=fake_transport,
        spend_ledger=unk,
    )
    with pytest.raises(UnknownPriceError):
        gj_unk(["a", "b"], prompts=["p", "p"])
    assert calls == 0

    # Existing caller with no SpendLedger works identically
    plain_fn = group_judge_reward(
        "judge:group:gpt-4o-mini?permutations=2",
        transport=fake_transport,
    )
    out = plain_fn(["a", "b"], prompts=["p", "p"])
    assert len(out) == 2 and all(v is not None for v in out)
    assert calls == 2


# ---------------------------------------------------------------------------
# 2. Deterministic Planner (actuator/recipes/plan.py)
# ---------------------------------------------------------------------------


def _sample_hf_config() -> dict[str, Any]:
    return {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "vocab_size": 32000,
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }


def _sample_recipe_doc() -> dict[str, Any]:
    return {
        "run": {"id": "plan-smoke", "seed": 42},
        "model": "Qwen/Qwen3-0.6B",
        "quantization": "nf4",
        "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
        "transform": {"kind": "sft", "dataset": "dummy.jsonl"},
        "budget": {"steps": 100},
        "training": {
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 8,
            "max_length": 512,
        },
        "eval": {"mode": "fast"},
        "export": {"format": "adapter"},
        "report": "runs/plan-smoke/",
    }


def test_compute_auto_lr_sqrt_scaling_and_sig_figs() -> None:
    # Default effective batch per method yields its exact calibrated default LR (no 4x cut!)
    assert compute_auto_lr("sft", 8, lora=True) == pytest.approx(2.0e-4)
    assert compute_auto_lr("sft", 8, lora=False) == pytest.approx(2.0e-5)
    assert compute_auto_lr("dpo", 8, lora=True) == pytest.approx(1.0e-5)
    assert compute_auto_lr("grpo", 8, lora=True) == pytest.approx(5.0e-6)
    assert compute_auto_lr("embed", 16, lora=True) == pytest.approx(1.0e-4)
    assert compute_auto_lr("decision", 64, lora=True) == pytest.approx(1.0e-3)
    # Scaling up from SFT default batch 8: batch 32 = 4x -> sqrt(4) = 2x -> 4e-4
    assert compute_auto_lr("sft", 32, lora=True) == pytest.approx(4.0e-4)
    # Batch 16 = 2x -> 2e-4 * sqrt(2) = 2.8284e-4 -> rounded to 3 sig figs: 2.83e-4
    assert compute_auto_lr("sft", 16, lora=True) == pytest.approx(2.83e-4)
    # Batch 2 = 1/4 -> sqrt(1/4) = 0.5 -> 1e-4
    assert compute_auto_lr("sft", 2, lora=True) == pytest.approx(1.0e-4)
    # Custom base_lr override (with default ref batch 8 -> batch 32 = 2x -> 2e-4)
    assert compute_auto_lr("sft", 32, base_lr=1.0e-4) == pytest.approx(2.0e-4)


def test_plan_recipe_vram_auto_lr_honest_usd_and_cost_refusal() -> None:
    cuda_machine = Machine(
        kind="cuda",
        gpu_memory_gib=(24.0,),
        gpu_ids=("GPU-test-0",),
        card_memory_gib=(24.0,),
        card_compute_cap=((8, 6),),
    )
    doc = _sample_recipe_doc()

    # Default mode: NEVER mutates default LR; NEVER fabricates GPU USD or ETA
    default_plan = plan_recipe(
        doc,
        model_config=_sample_hf_config(),
        machine=cuda_machine,
        lr_mode="default",
    )
    assert default_plan.ok is True
    assert default_plan.refusal_reason is None
    assert default_plan.lr_mode == "default"
    assert default_plan.learning_rate == pytest.approx(2.0e-4)
    assert default_plan.effective_batch_size == 32
    assert default_plan.compiled_steps == 100
    assert default_plan.estimated_tokens == 100 * 32 * 512
    assert default_plan.vram["fit"] == "fits"
    assert default_plan.vram["weights_gib"] is not None and default_plan.vram["weights_gib"] > 0
    assert default_plan.vram["peak_gib"] is not None and default_plan.vram["peak_gib"] < 24.0
    assert default_plan.cost["estimated_gpu_usd"] is None
    assert default_plan.cost["estimated_seconds"] is None
    assert default_plan.device_probe is None

    # Opt-in auto-LR mode scales from SFT default batch 8 -> batch 32 (4x) -> 2x LR = 4.0e-4
    auto_plan = plan_recipe(
        doc,
        model_config=_sample_hf_config(),
        machine=cuda_machine,
        lr_mode="auto",
    )
    assert auto_plan.lr_mode == "auto"
    assert auto_plan.learning_rate == pytest.approx(4.0e-4)

    # At default effective batch (2 * 4 = 8), auto-LR equals exact calibrated default LR (2.0e-4)
    default_batch_doc = dict(doc)
    default_batch_doc["training"] = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_length": 512,
        "lr_mode": "auto",
    }
    auto_default_plan = plan_recipe(
        default_batch_doc,
        model_config=_sample_hf_config(),
        machine=cuda_machine,
    )
    assert auto_default_plan.lr_mode == "auto"
    assert auto_default_plan.effective_batch_size == 8
    assert auto_default_plan.learning_rate == pytest.approx(2.0e-4)

    # Explicit GPU hourly rate + seconds_per_step -> honest USD + pre-spend refusal
    # 100 steps * 36s/step = 3600s = 1h * $4.00/h = $4.00 > max_cost_usd=$2.00
    refused_plan = plan_recipe(
        doc,
        model_config=_sample_hf_config(),
        machine=cuda_machine,
        gpu_hourly_usd=4.00,
        seconds_per_step=36.0,
        max_cost_usd=2.00,
    )
    assert refused_plan.ok is False
    assert refused_plan.refusal_reason == "planned_cost_exceeds_max_cost_usd"
    assert refused_plan.cost["estimated_gpu_usd"] == pytest.approx(4.0)
    assert refused_plan.cost["estimated_total_usd"] == pytest.approx(4.0)

    # Unknown API model price under max_cost_usd fails closed
    unknown_api_plan = plan_recipe(
        doc,
        model_config=_sample_hf_config(),
        machine=cuda_machine,
        api_calls=10,
        api_model="unlisted-judge-9000",
        api_input_tokens_per_call=500,
        api_output_tokens_per_call=100,
        max_cost_usd=5.00,
    )
    assert unknown_api_plan.ok is False
    assert unknown_api_plan.refusal_reason == "unknown_api_price"


# ---------------------------------------------------------------------------
# 3. Zero-Weight Raw File Preview (corpus inspect --preview & data validate --preview)
# ---------------------------------------------------------------------------


def test_zero_weight_corpus_inspect_and_data_validate_preview(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_traces = tmp_path / "traces.jsonl"
    rows = [
        {
            "messages": [
                {"role": "system", "content": "You are a concise SQL assistant."},
                {"role": "user", "content": "Count active users from accounts table."},
                {"role": "assistant", "content": "SELECT COUNT(*) FROM accounts WHERE active = TRUE;"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Explain HTTP 429 briefly."},
                {"role": "assistant", "content": "HTTP 429 indicates Too Many Requests (rate limit exceeded)."},
            ]
        },
    ]
    raw_traces.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # 1. Corpus pull + inspect_corpus(..., preview=2)
    corpus_dir = tmp_path / "corpus"
    pull_trace_corpus(str(raw_traces), out_dir=corpus_dir, shape="sft")
    report = inspect_corpus(corpus_dir, verify=True, preview=2)
    assert report["integrity_ok"] is True
    assert len(report["preview"]) == 2
    first = report["preview"][0]
    assert first["estimated_tokens"] > 0
    assert 0.0 < first["trained_pct"] < 100.0
    assert "Count active users" in first["context_preview"]
    assert "SELECT COUNT(*)" in first["train_preview"]

    # 2. data validate --preview 2 --quality-json works AND data preview <spec> still exists
    parser = argparse.ArgumentParser()
    data_cli.add_arguments(parser)

    # Confirm existing `data preview <spec>` is intact (zero collision!)
    preview_ns = parser.parse_args(["preview", "my-concept.yaml"])
    assert preview_ns.data_command == "preview"

    validate_ns = parser.parse_args(["validate", str(raw_traces), "--preview", "2", "--quality-json"])
    assert validate_ns.data_command == "validate"
    assert validate_ns.preview == 2
    rc = data_cli.run(validate_ns)
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert len(out_json["preview"]) == 2
    assert out_json["preview"][1]["trained_pct"] > 0.0

    # Also check preference rows preview directly
    pref_prev = preview_rows(
        [{"prompt": "Hi", "chosen": "Hello there!", "rejected": "No"}],
        limit=1,
    )
    assert len(pref_prev) == 1
    assert "[chosen]" in pref_prev[0]["train_preview"]


# ---------------------------------------------------------------------------
# 4. Context Cartridge Specialist (Pure-Python & Bundle Integrity)
# ---------------------------------------------------------------------------


def test_cartridge_contract_top_k_kl_ship_gate_and_bundle_integrity(tmp_path: Path) -> None:
    assert CARTRIDGE_KIND == "prefix_soft_prompt"
    assert "cartridge.safetensors" in CARTRIDGE_SUPPORTED_OUTPUTS
    assert "load_cartridge_prefix" in CARTRIDGE_SUPPORTED_OUTPUTS

    # Identical distributions -> 0 KL; diverging distributions -> > 0 KL
    t_logits = [5.0, 4.0, 1.0, 0.0, -2.0]
    assert top_k_kl_from_logits(t_logits, t_logits, top_k=3) == pytest.approx(0.0, abs=1e-9)
    kl_diff = top_k_kl_from_logits(t_logits, [0.0, 4.0, 5.0, 0.0, -2.0], top_k=3)
    assert kl_diff > 0.5

    norm = normalize_cartridge_rows(
        [
            {"prompt": "Who founded Acme?", "completion": "Jane Doe founded Acme."},
            {"messages": [{"role": "user", "content": "Where is HQ?"}, {"role": "assistant", "content": "Austin."}]},
        ]
    )
    assert len(norm) == 2

    # Ship-Gate verdicts (requires n >= 6 and exact one-sided sign-test p < 0.05)
    cert = evaluate_cartridge_ship_gate(
        [2.0, 1.8, 2.2, 1.9, 2.1, 1.7],
        [0.6, 0.5, 0.7, 0.6, 0.5, 0.4],
        min_eval_items=6,
    )
    assert cert["certified"] is True
    assert cert["verdict"] == "improved"
    assert cert["p_value"] < 0.05
    assert cert["kl_reduction"] > 1.0

    # 4/4 has exact sign-test p = 1/16 = 0.0625 >= 0.05 -> NOT certified even if min_eval_items=4
    underpowered = evaluate_cartridge_ship_gate(
        [2.0, 1.8, 2.2, 1.9],
        [0.6, 0.5, 0.7, 0.6],
        min_eval_items=4,
    )
    assert underpowered["certified"] is False
    assert underpowered["verdict"] == "inconclusive"
    assert underpowered["p_value"] == pytest.approx(0.0625, abs=1e-6)

    reg = evaluate_cartridge_ship_gate(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.2, 1.3, 1.1, 1.4, 1.2, 1.3],
        min_eval_items=6,
    )
    assert reg["certified"] is False
    assert reg["verdict"] == "regressed"

    inc = evaluate_cartridge_ship_gate([2.0, 1.8], [0.5, 0.4], min_eval_items=6)
    assert inc["certified"] is False
    assert inc["verdict"] == "inconclusive"

    # Prompt-less baseline alignment & context truncation honesty
    from actuator.adapters.specialist.cartridge import (
        _align_teacher_and_base_logits,
        _check_context_budget,
    )

    t_seq = ["pred_a0", "pred_a1", "pred_a2", "pred_a3"]
    b_seq = ["pred_a1", "pred_a2", "pred_a3", "pred_eof"]
    t_al, b_al = _align_teacher_and_base_logits(t_seq, b_seq, has_prompt=False)
    assert t_al == ["pred_a1", "pred_a2", "pred_a3"]
    assert b_al == ["pred_a1", "pred_a2", "pred_a3"]

    t_p, b_p = _align_teacher_and_base_logits(t_seq, t_seq, has_prompt=True)
    assert t_p == t_seq and b_p == t_seq

    budget_ok = _check_context_budget(200, 1024, [100, 120], strict_context=True)
    assert budget_ok["context_truncated"] is False
    assert budget_ok["context_token_count"] == 200
    assert budget_ok["context_tokens_used"] == 200

    budget_trunc = _check_context_budget(950, 1024, [100, 200], strict_context=False)
    assert budget_trunc["context_truncated"] is True
    assert budget_trunc["context_token_count"] == 950
    assert budget_trunc["context_tokens_used"] == 824

    with pytest.raises(Exception, match="truncated"):
        _check_context_budget(950, 1024, [100, 200], strict_context=True)

    # Bundle write + verified zero-torch load + tamper detection
    bundle_dir = tmp_path / "cartridge-bundle"
    bundle_dir.mkdir()
    prefix = np.linspace(-0.5, 0.5, num=8 * 16, dtype=np.float32).reshape(8, 16)
    st_np.save_file({"prefix_embeddings": prefix}, str(bundle_dir / CARTRIDGE_WEIGHTS_FILENAME))
    (bundle_dir / CARTRIDGE_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "format": "cartridge_bundle",
                "format_version": 1,
                "cartridge_kind": CARTRIDGE_KIND,
                "base_model": "Qwen/Qwen3-0.6B",
                "num_prefix_tokens": 8,
                "hidden_size": 16,
                "top_k": 20,
                "temperature": 1.0,
            }
        ),
        encoding="utf-8",
    )
    (bundle_dir / CARTRIDGE_EVAL_FILENAME).write_text(json.dumps(cert), encoding="utf-8")
    _mpath, msha = write_cartridge_bundle_manifest(
        bundle_dir,
        split_manifest_sha256="a" * 64,
        base_model="Qwen/Qwen3-0.6B",
    )
    verified = verify_cartridge_bundle(bundle_dir)
    assert verified["manifest_sha256"] == msha

    loaded = load_cartridge_prefix(bundle_dir, expected_base_model="Qwen/Qwen3-0.6B")
    assert loaded.num_prefix_tokens == 8
    assert loaded.hidden_size == 16
    assert loaded.bundle_manifest_sha256 == msha
    assert np.allclose(loaded.prefix_embeddings, prefix)

    with pytest.raises(ContractMismatch):
        load_cartridge_prefix(bundle_dir, expected_base_model="other/model")

    # Tamper with cartridge.safetensors -> IntegrityError
    raw_w = (bundle_dir / CARTRIDGE_WEIGHTS_FILENAME).read_bytes()
    (bundle_dir / CARTRIDGE_WEIGHTS_FILENAME).write_bytes(raw_w[:-1] + bytes([raw_w[-1] ^ 0xFF]))
    with pytest.raises(IntegrityError):
        load_cartridge_prefix(bundle_dir)


# ---------------------------------------------------------------------------
# 5. Fast Frozen-Head Mixed Reward Specialist (End-to-End Zero-Torch)
# ---------------------------------------------------------------------------


def test_reward_head_mixed_training_ship_gate_and_handle(tmp_path: Path) -> None:
    # Build linearly separable mixed pairwise + pointwise rows with deterministic features
    rows: list[dict[str, Any]] = []
    for i in range(24):
        rows.append(
            {
                "group_id": f"pair-{i}",
                "prompt": f"Solve task {i}",
                "chosen": f"GOOD accurate verified answer {i}",
                "rejected": f"BAD wrong broken answer {i}",
            }
        )
    for i in range(16):
        good = (i % 2) == 0
        rows.append(
            {
                "group_id": f"pt-{i}",
                "prompt": f"Grade rubric item {i}",
                "completion": f"{'GOOD' if good else 'BAD'} rubric response {i}",
                "scores": {"accuracy": 1.0 if good else 0.0},
            }
        )

    norm = normalize_reward_rows(rows, rubric="accuracy")
    assert norm["counts"]["pairwise"] == 24
    assert norm["counts"]["pointwise"] == 16
    assert set(norm["loss_modes"]) == {"pairwise_bradley_terry", "pointwise_bce"}

    def deterministic_extractor(texts: list[str] | tuple[str, ...]) -> np.ndarray:
        vecs = []
        for idx, txt in enumerate(texts):
            sig = 1.5 if "GOOD" in txt else -1.5
            noise = ((idx % 7) - 3) * 0.05
            vecs.append([sig, sig * 0.5 + noise, 0.25, -sig * 0.3])
        return np.asarray(vecs, dtype=np.float64)

    recipe = SimpleNamespace(
        model="Qwen/Qwen3-0.6B",
        run=SimpleNamespace(seed=7),
        transform=SimpleNamespace(
            kind="reward_head",
            reward_head={
                "rubric": "accuracy",
                "epochs": 40,
                "select_fraction": 0.2,
                "report_fraction": 0.2,
                "min_eval_items": 4,
            },
        ),
        eval=SimpleNamespace(strict_gate=False),
        trainer_args={},
    )

    out_dir = tmp_path / "reward-head-bundle"
    res = run_reward_head_recipe(
        recipe,
        rows=rows,
        run_dir=tmp_path,
        output_dir=out_dir,
        feature_extractor=deterministic_extractor,
    )
    assert res.kind == "reward_head"
    assert res.artifact_kind == "reward_head_bundle"
    assert res.ship_gate_summary is not None
    assert res.ship_gate_summary["certified"] is True
    assert res.ship_gate_summary["pairwise_accuracy"] >= 0.9
    assert res.ship_gate_summary["auroc"] >= 0.9

    # Load verified handle with zero PyTorch and score/compare
    handle = open_reward_head(out_dir, feature_extractor=deterministic_extractor)
    assert handle.bundle_manifest_sha256 == res.bundle_manifest_sha256
    cmp = handle.compare("Solve task X", "GOOD clear answer", "BAD terrible answer")
    assert cmp["preferred"] == "chosen"
    assert cmp["chosen_score"] > cmp["rejected_score"]
    assert cmp["preference_probability"] > 0.7

    # Tamper detection on reward_head.safetensors
    w_path = out_dir / "reward_head.safetensors"
    orig = w_path.read_bytes()
    w_path.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    with pytest.raises(IntegrityError):
        open_reward_head(out_dir, feature_extractor=deterministic_extractor)

    # Ship-Gate regression, significance, and within-prompt ranking accuracy checks
    reg_gate = evaluate_reward_ship_gate(
        pairwise_chosen_scores=[-1.0, -0.5, -2.0, -1.5, -1.0, -0.8, -1.2, -0.9],
        pairwise_rejected_scores=[1.0, 0.5, 2.0, 1.5, 1.0, 0.8, 1.2, 0.9],
        min_eval_items=8,
    )
    assert reg_gate["certified"] is False
    assert reg_gate["verdict"] == "regressed"

    # Underpowered (4/4 -> p=0.0625 >= 0.05) must NOT certify even if min_eval_items=4
    under_rm = evaluate_reward_ship_gate(
        pairwise_chosen_scores=[2.0, 2.0, 2.0, 2.0],
        pairwise_rejected_scores=[-2.0, -2.0, -2.0, -2.0],
        min_eval_items=4,
    )
    assert under_rm["certified"] is False
    assert under_rm["verdict"] == "inconclusive"

    # Within-prompt macro-averaged accuracy alongside pooled AUROC (8/8 -> p < 0.05)
    sig_rm = evaluate_reward_ship_gate(
        pairwise_chosen_scores=[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        pairwise_rejected_scores=[-2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
        pairwise_prompts=["p1", "p1", "p2", "p3", "p4", "p5", "p6", "p7"],
    )
    assert sig_rm["certified"] is True
    assert sig_rm["within_prompt_accuracy"] == pytest.approx(1.0)
    assert sig_rm["p_value"] < 0.05

    # Pointwise class-imbalance guard: 7/8 positive with AUROC = 4/7 = 0.5714
    # must NEVER certify "improved" under Mann-Whitney U / permutation test!
    imbalanced_pt = evaluate_reward_ship_gate(
        pointwise_logits=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.55],
        pointwise_labels=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        min_eval_items=8,
    )
    assert imbalanced_pt["auroc"] == pytest.approx(4.0 / 7.0, abs=1e-5)
    assert imbalanced_pt["p_value"] == pytest.approx(0.5, abs=1e-5)
    assert imbalanced_pt["certified"] is False
    assert imbalanced_pt["verdict"] == "inconclusive"

    # Balanced 8-item pointwise perfect separation (4 pos > 4 neg, AUROC=1.0) -> exact p = 1/70 < 0.05
    balanced_pt = evaluate_reward_ship_gate(
        pointwise_logits=[2.0, 1.8, 1.5, 1.2, -1.2, -1.5, -1.8, -2.0],
        pointwise_labels=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        min_eval_items=8,
    )
    assert balanced_pt["auroc"] == pytest.approx(1.0)
    assert balanced_pt["p_value"] == pytest.approx(1.0 / 70.0, abs=1e-5)
    assert balanced_pt["certified"] is True
    assert balanced_pt["verdict"] == "improved"

    # Large-n pointwise (20 items -> C(20,10)=184,756 > 20,000 -> seeded Monte Carlo)
    mc_pt = evaluate_reward_ship_gate(
        pointwise_logits=[2.0 + 0.1 * i for i in range(10)] + [-2.0 - 0.1 * i for i in range(10)],
        pointwise_labels=[1.0] * 10 + [0.0] * 10,
        min_eval_items=8,
    )
    assert mc_pt["auroc"] == pytest.approx(1.0)
    assert mc_pt["p_value"] < 0.01
    assert mc_pt["certified"] is True


def test_spend_ledger_cross_process_persistence_and_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.audit.spend import SPEND_LEDGER_PATH_ENV, active_spend_ledger

    ledger_file = tmp_path / "shared-spend.json"
    parent = SpendLedger.from_env_or_create(
        max_cost_usd=2.0, gpu_hourly_usd=3.60, ledger_path=ledger_file
    )
    parent.reserve_and_record("gpt-4o", input_tokens=100_000, output_tokens=50_000)  # $0.75
    assert ledger_file.is_file()

    # Simulate child process inheriting ACTUATOR_SPEND_LEDGER_PATH
    child_code = (
        "from actuator.audit.spend import active_spend_ledger\n"
        "led = active_spend_ledger()\n"
        "assert led is not None\n"
        "led.record_gpu_seconds(600.0)\n"  # $0.60
    )
    env = dict(**__import__("os").environ, **{SPEND_LEDGER_PATH_ENV: str(ledger_file)})
    subprocess.run(
        [sys.executable, "-c", child_code],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
    )
    # Parent observes child's spend automatically
    assert parent.total_usd == pytest.approx(1.35, rel=1e-4)

    # record_gpu_seconds(raise_on_exceed=False) records overage without raising
    over_cost = parent.record_gpu_seconds(3600.0, raise_on_exceed=False)  # +$3.60 -> $4.95 > $2.0
    assert over_cost == pytest.approx(3.60, rel=1e-5)
    assert parent.total_usd == pytest.approx(4.95, rel=1e-4)
    assert parent.stopped_budget is True

    # SpendLimitTrainerCallback stops training cleanly once budget exhausted
    from actuator.adapters.trl.appliance import _spend_limit_callback

    cb = _spend_limit_callback(parent)
    ctrl = SimpleNamespace(should_training_stop=False)
    state = SimpleNamespace(is_world_process_zero=True)
    cb.on_train_begin(None, state, ctrl)
    assert ctrl.should_training_stop is True

    # Providers & judge_llm metering against active_spend_ledger()
    from actuator.eval import judge_llm, providers

    tiny_api = SpendLedger(max_cost_usd=0.000001)
    with use_spend_ledger(tiny_api):
        with pytest.raises(SpendLimitExceededError):
            providers.complete_text_with_usage("openai/gpt-4o", "hello", emit_notice=False)
    assert tiny_api.stopped_budget is True

    tiny_judge_api = SpendLedger(max_cost_usd=0.000001)
    jcfg = judge_llm.JudgeConfig(
        model="gpt-4o",
        base_url="https://api.openai.com/v1",
        provider_kind="openai_compat",
        max_tokens=128,
    )
    with use_spend_ledger(tiny_judge_api):
        with pytest.raises(SpendLimitExceededError):
            judge_llm._http_complete(jcfg, "gpt-4o", [{"role": "user", "content": "Compare A and B"}])
    assert tiny_judge_api.stopped_budget is True
    assert active_spend_ledger() is None


def test_train_compile_auto_lr_matches_plan_and_exclude_notice_always_emitted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from actuator.cli._main import main as cli_main

    train_file = tmp_path / "train.jsonl"
    rows = [
        {
            "task_id": f"clean-{i}",
            "messages": [
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": f"Answer {i}"},
            ],
        }
        for i in range(16)
    ]
    train_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Verify --lr-mode auto writes the exact same LR into compiled recipe as --plan
    # and --exclude-datasets-of reports 0 removed rows cleanly in notices.
    rc = cli_main(
        [
            "train",
            str(train_file),
            "--model",
            "Qwen/Qwen3-0.6B",
            "--steps",
            "10",
            "--lr-mode",
            "auto",
            "--exclude-datasets-of",
            "nonmatching-task-id",
            "--plan",
            "--json",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["refused"] is None
    recipe_doc = yaml.safe_load(payload["recipe"])
    compiled_lr = float(recipe_doc["training"]["learning_rate"])
    plan_lr = float(payload["run_plan"]["learning_rate"])
    assert compiled_lr == pytest.approx(plan_lr, rel=1e-9)
    notes = (payload.get("plan") or {}).get("notes") or []
    assert any("removed 0 contaminated row(s)" in str(n) for n in notes)


def test_shipgate_default_advisory_passing_certifies_and_narrates() -> None:
    from actuator.audit.narrate import plain_gate
    from actuator.audit.shipgate import UNVERIFIED_OVERRIDE_REASON, ship_gate
    from actuator.eval.heldout import HeldoutScore

    ref = HeldoutScore(metric="nll", values=(2.0,) * 12)
    better = HeldoutScore(metric="nll", values=(1.0,) * 12)
    worse = HeldoutScore(metric="nll", values=(3.0,) * 12)

    # Default strict_gate=False passing verdict MUST remain status="certified" & certified=True
    gv_ok = ship_gate({"heldout": (ref, better)}, strict_gate=False)
    assert gv_ok.status == "certified"
    assert gv_ok.certified is True
    assert gv_ok.blocks_export is False
    assert gv_ok.override_reason == ""
    text_ok = plain_gate(
        {"ship_gate": gv_ok.as_dict(), "preserved": [], "data": {"held_back": 12}}
    )
    assert isinstance(text_ok, str) and text_ok

    # Default strict_gate=False regressed verdict stays in valid vocabulary & records override_reason
    gv_reg = ship_gate({"heldout": (ref, worse)}, strict_gate=False)
    assert gv_reg.status == "regressed"
    assert gv_reg.certified is False
    assert gv_reg.blocks_export is False
    assert gv_reg.override_reason == UNVERIFIED_OVERRIDE_REASON
    text_reg = plain_gate(
        {"ship_gate": gv_reg.as_dict(), "preserved": [], "data": {"held_back": 12}}
    )
    assert isinstance(text_reg, str) and text_reg


def test_specialist_dispatcher_unknown_kind_refuses(tmp_path: Path) -> None:
    bad_recipe = SimpleNamespace(transform=SimpleNamespace(kind="unknown_specialist"))
    with pytest.raises(Exception, match="Unsupported specialist"):
        run_specialist_recipe(bad_recipe, rows=[], run_dir=tmp_path, output_dir=tmp_path)


# ---------------------------------------------------------------------------
# 6. Catalog Recipes & Zero-Torch Top-Level Import Invariant
# ---------------------------------------------------------------------------


def test_catalog_recipes_valid_yaml() -> None:
    cartridge_yaml = REPO_ROOT / "recipes/catalog/distill/context-cartridge.yaml"
    reward_yaml = REPO_ROOT / "recipes/catalog/preference/reward-specialist.yaml"
    assert cartridge_yaml.is_file()
    assert reward_yaml.is_file()

    c_doc = yaml.safe_load(cartridge_yaml.read_text(encoding="utf-8"))
    r_doc = yaml.safe_load(reward_yaml.read_text(encoding="utf-8"))
    assert c_doc["transform"]["kind"] == "cartridge"
    assert c_doc["transform"]["cartridge"]["top_k"] == 20
    assert r_doc["transform"]["kind"] == "reward_head"
    assert r_doc["export"]["format"] == "bundle"


def test_zero_torch_top_level_imports() -> None:
    code = (
        "import sys\n"
        "import actuator.audit.spend\n"
        "import actuator.recipes.plan\n"
        "import actuator.adapters.specialist\n"
        "import actuator.adapters.specialist.cartridge\n"
        "import actuator.adapters.specialist.reward_head\n"
        "import actuator.probes.judge\n"
        "import actuator.probes.group_judge\n"
        "import actuator.data.corpus\n"
        "import actuator.data.cli\n"
        "assert 'torch' not in sys.modules, 'torch imported at top level!'\n"
        "print('ZERO_TORCH_OK')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in done.stdout


def test_spend_limit_callback_distributed_all_reduce_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """SpendLimitTrainerCallback synchronizes stop decisions across distributed ranks via MAX all_reduce."""
    import types

    from actuator.adapters.trl.appliance import _spend_limit_callback

    class _FakeTensor:
        def __init__(self, vals: list[int]) -> None:
            self.vals = list(vals)

        def item(self) -> int:
            return self.vals[0]

    reduce_calls: list[int] = []

    class _FakeReduceOp:
        MAX = "MAX"

    class _FakeDist:
        ReduceOp = _FakeReduceOp

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def get_backend() -> str:
            return "gloo"

        @staticmethod
        def all_reduce(tensor: _FakeTensor, op: Any = None) -> None:
            assert op == _FakeReduceOp.MAX
            reduce_calls.append(tensor.vals[0])
            # Simulate rank 0 having decided to stop (1) while rank 1 had local_stop=0 -> MAX=1
            tensor.vals[0] = 1

    fake_torch = types.ModuleType("torch")
    fake_torch.int32 = "int32"  # type: ignore[attr-defined]
    fake_torch.device = lambda name, *_a: name  # type: ignore[attr-defined]
    fake_torch.tensor = lambda vals, **_kw: _FakeTensor(vals)  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.distributed = _FakeDist  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", _FakeDist)

    # Non-zero rank with local ledger below cap still receives rank 0's stop decision via all_reduce(MAX)
    rank1_ledger = SpendLedger(max_cost_usd=10.0, gpu_hourly_usd=3.60)
    cb = _spend_limit_callback(rank1_ledger, num_processes=2)
    ctrl = SimpleNamespace(should_training_stop=False)
    rank1_state = SimpleNamespace(is_world_process_zero=False)
    cb.on_step_end(None, rank1_state, ctrl)
    assert ctrl.should_training_stop is True
    assert reduce_calls == [0]

    # on_log under distributed does not trigger asymmetric collective or local stop
    ctrl_log = SimpleNamespace(should_training_stop=False)
    cb.on_log(None, rank1_state, ctrl_log)
    assert ctrl_log.should_training_stop is False
    assert len(reduce_calls) == 1


def test_compute_auto_lr_matches_all_76_schema_defaults() -> None:
    """compute_auto_lr matches schema.training_defaults across all 76 (kind, lora, on_policy)
    combinations, including full-weight on-policy distillation (1e-6)."""
    from actuator.recipes.plan import DEFAULT_EFFECTIVE_BATCH, compute_auto_lr, default_reference_batch
    from actuator.recipes.schema import training_defaults

    all_kinds = [k for k in DEFAULT_EFFECTIVE_BATCH if k != "sdft"]
    assert len(all_kinds) == 19
    checked = 0
    for kind in all_kinds:
        for lora in (True, False):
            for on_policy in (False, True):
                ref_batch = default_reference_batch(kind, lora=lora, on_policy=on_policy)
                expected_lr = float(
                    training_defaults(kind, lora=lora, on_policy=on_policy)["training.learning_rate"][0]
                )
                got_lr = compute_auto_lr(kind, ref_batch, lora=lora, on_policy=on_policy)
                assert got_lr == pytest.approx(expected_lr), (
                    f"Mismatch for kind={kind!r}, lora={lora}, on_policy={on_policy}: "
                    f"got {got_lr}, expected {expected_lr}"
                )
                checked += 1
    assert checked == 76

    # Explicit checks for full-weight on-policy distillation variants (all 1e-6).
    assert compute_auto_lr("distill", 8, lora=False, on_policy=True) == pytest.approx(1e-6)
    assert compute_auto_lr("self_distill", 8, lora=False) == pytest.approx(1e-6)
    assert compute_auto_lr("sdft", 8, lora=False) == pytest.approx(1e-6)
    assert compute_auto_lr("sdpo", 8, lora=False) == pytest.approx(1e-6)
    assert compute_auto_lr("mopd", 8, lora=False) == pytest.approx(1e-6)


# ---------------------------------------------------------------------------
# 7. CSPD (arXiv:2611.27376) Fingerprints, Insertion, Composition & CLI
# ---------------------------------------------------------------------------


def _write_synthetic_cspd_bundle(
    dest: Path,
    *,
    weights: np.ndarray,
    model_cfg: dict[str, Any],
    tok_fp: str,
    base_model: str = "Qwen/Qwen3-4B",
    revision: str | None = "a" * 40,
    insert_position: str = "system_start",
    mode: str = "rl_expert",
    system_header_token_ids: list[int] | None = None,
    bos_token_id: int | None = None,
    include_fingerprint: bool = True,
    weights_digest: str | None = None,
    live_weights_digest: str | None = None,
) -> tuple[Path, str]:
    from actuator.adapters.specialist.cartridge import (
        compute_base_model_arch_fingerprint,
        compute_base_model_fingerprint,
    )

    dest.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(weights, dtype=np.float32)
    st_np.save_file({"prefix_embeddings": arr}, str(dest / CARTRIDGE_WEIGHTS_FILENAME))
    arch_fp = compute_base_model_arch_fingerprint(model_cfg)
    bm_fp = compute_base_model_fingerprint(
        model_cfg, tokenizer_fingerprint=tok_fp, base_model_revision=revision
    )
    cfg_doc: dict[str, Any] = {
        "format": "cartridge_bundle",
        "format_version": 1,
        "cartridge_kind": CARTRIDGE_KIND,
        "mode": mode,
        "insert_position": insert_position,
        "base_model": base_model,
        "base_model_revision": revision,
        "tokenizer_fingerprint": tok_fp,
        "num_prefix_tokens": int(arr.shape[0]),
        "hidden_size": int(arr.shape[1]),
        "max_position_embeddings": int(model_cfg.get("max_position_embeddings", 4096)),
        "master_dtype": "float32",
        "forward_dtype": "bfloat16",
        "weights_file": CARTRIDGE_WEIGHTS_FILENAME,
        "supported_outputs": list(CARTRIDGE_SUPPORTED_OUTPUTS),
    }
    if include_fingerprint:
        cfg_doc["base_model_arch_fingerprint"] = arch_fp
        cfg_doc["base_model_fingerprint"] = bm_fp
    if weights_digest is not None:
        cfg_doc["base_model_weights_digest"] = weights_digest
    if live_weights_digest is not None:
        cfg_doc["base_model_live_weights_digest"] = live_weights_digest
    if system_header_token_ids is not None:
        cfg_doc["system_header_token_ids"] = system_header_token_ids
    if bos_token_id is not None:
        cfg_doc["bos_token_id"] = bos_token_id
    (dest / CARTRIDGE_CONFIG_FILENAME).write_text(
        json.dumps(cfg_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _mpath, msha = write_cartridge_bundle_manifest(
        dest,
        eval_report_filename=None,
        split_manifest_sha256="b" * 64,
        base_model=base_model,
        base_model_revision=revision,
        tokenizer_fingerprint=tok_fp,
        base_model_fingerprint=bm_fp if include_fingerprint else None,
    )
    return dest, bm_fp


def test_cspd_fingerprint_fail_closed_insert_position_and_composition(tmp_path: Path) -> None:
    import actuator
    from actuator.adapters.specialist.cartridge import (
        _find_insert_index,
        compute_base_model_arch_fingerprint,
        compute_base_model_fingerprint,
        compute_tokenizer_fingerprint,
    )
    from actuator.cli import compress as compress_cli
    from actuator.compress.soft_prompt import compose_soft_prompts
    from actuator.errors import ActuatorRefusal

    assert actuator.load_cartridge is load_cartridge_prefix
    assert actuator.compose_soft_prompts is compose_soft_prompts

    cfg_qwen = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 16,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 9728,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "max_position_embeddings": 1024,
    }
    cfg_other_arch = {**cfg_qwen, "num_hidden_layers": 28}
    cfg_other_hidden = {**cfg_qwen, "hidden_size": 32}
    tok_fp = compute_tokenizer_fingerprint({"vocab_size": 151936, "eos_token_id": 151645, "bos_token_id": None})

    w1 = np.full((256, 16), 1.0, dtype=np.float32)
    w2 = np.full((256, 16), 2.0, dtype=np.float32)
    b1, fp1 = _write_synthetic_cspd_bundle(
        tmp_path / "p_math",
        weights=w1,
        model_cfg=cfg_qwen,
        tok_fp=tok_fp,
        system_header_token_ids=[151644, 8948, 198],
    )
    b2, fp2 = _write_synthetic_cspd_bundle(
        tmp_path / "p_format",
        weights=w2,
        model_cfg=cfg_qwen,
        tok_fp=tok_fp,
        system_header_token_ids=[151644, 8948, 198],
    )
    assert fp1 == fp2 == compute_base_model_fingerprint(
        cfg_qwen, tokenizer_fingerprint=tok_fp, base_model_revision="a" * 40
    )

    # Valid load with matching pinned config/fingerprint passes; arch-only dict without revision/digest fails closed
    cfg_qwen_pinned = {**cfg_qwen, "_commit_hash": "a" * 40}
    loaded_ok = load_cartridge_prefix(
        b1, expected_base_model_fingerprint=fp1, model_config=cfg_qwen_pinned
    )
    assert loaded_ok.insert_position == "system_start"
    assert loaded_ok.base_model_fingerprint == fp1
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        load_cartridge_prefix(b1, expected_base_model_fingerprint=fp1, model_config=cfg_qwen)
    # Explicit opt-out verify_contract=False allows arch-only checking without target identity.
    assert (
        load_cartridge_prefix(
            b1, expected_base_model_fingerprint=fp1, model_config=cfg_qwen, verify_contract=False
        ).num_prefix_tokens
        == 256
    )

    with pytest.raises(ContractMismatch):
        load_cartridge_prefix(b1, expected_base_model_fingerprint="0" * 64)
    with pytest.raises(ContractMismatch):
        load_cartridge_prefix(b1, model_config={**cfg_other_arch, "_commit_hash": "a" * 40})

    # Both concat orders preserve exact embeddings and provenance
    out_12 = tmp_path / "composed_12"
    out_21 = tmp_path / "composed_21"
    res_12 = compose_soft_prompts([b1, b2], out_12, min_remaining_context=512)
    res_21 = compose_soft_prompts([b2, b1], out_21, min_remaining_context=512)
    assert res_12["num_prefix_tokens"] == 512
    assert res_21["num_prefix_tokens"] == 512
    assert res_12["remaining_context"] == 512
    c12 = load_cartridge_prefix(
        out_12, expected_base_model_fingerprint=fp1, model_config=cfg_qwen_pinned
    )
    c21 = load_cartridge_prefix(
        out_21, expected_base_model_fingerprint=fp1, model_config=cfg_qwen_pinned
    )
    assert np.allclose(c12.prefix_embeddings[:256], w1)
    assert np.allclose(c12.prefix_embeddings[256:], w2)
    assert np.allclose(c21.prefix_embeddings[:256], w2)
    assert np.allclose(c21.prefix_embeddings[256:], w1)
    assert len(c12.config["components"]) == 2

    # Fail-closed composition refusals: wrong fingerprint, wrong hidden_size, wrong insert_position, context overflow
    b_arch_diff, _ = _write_synthetic_cspd_bundle(
        tmp_path / "p_other_arch", weights=w2, model_cfg=cfg_other_arch, tok_fp=tok_fp
    )
    with pytest.raises(ContractMismatch):
        compose_soft_prompts([b1, b_arch_diff], tmp_path / "bad_fp")

    b_hid_diff, _ = _write_synthetic_cspd_bundle(
        tmp_path / "p_other_hid",
        weights=np.zeros((256, 32), dtype=np.float32),
        model_cfg=cfg_other_hidden,
        tok_fp=tok_fp,
    )
    with pytest.raises(ContractMismatch):
        compose_soft_prompts([b1, b_hid_diff], tmp_path / "bad_hid")

    b_pos_diff, _ = _write_synthetic_cspd_bundle(
        tmp_path / "p_prepend",
        weights=w2,
        model_cfg=cfg_qwen,
        tok_fp=tok_fp,
        insert_position="prepend",
        mode="context",
    )
    with pytest.raises(ContractMismatch):
        compose_soft_prompts([b1, b_pos_diff], tmp_path / "bad_pos")

    b_no_fp, _ = _write_synthetic_cspd_bundle(
        tmp_path / "p_nofp", weights=w2, model_cfg=cfg_qwen, tok_fp=tok_fp, include_fingerprint=False
    )
    with pytest.raises(ContractMismatch):
        compose_soft_prompts([b1, b_no_fp], tmp_path / "bad_nofp")

    with pytest.raises(ActuatorRefusal, match="context"):
        compose_soft_prompts([b1, b2], tmp_path / "bad_ctx", max_model_len=600, min_remaining_context=512)

    # system_start insertion logic: system header, <bos> fallback, and left-padding
    assert (
        _find_insert_index(
            [151644, 8948, 198, 10, 11],
            [1, 1, 1, 1, 1],
            insert_position="system_start",
            system_header_token_ids=[151644, 8948, 198],
            bos_token_id=None,
        )
        == 3
    )
    # Left-padded Llama-style <bos> without system turn -> preserves pad + <bos>
    assert (
        _find_insert_index(
            [0, 0, 128000, 42, 43],
            [0, 0, 1, 1, 1],
            insert_position="system_start",
            system_header_token_ids=[128000, 128006, 9125, 128007],
            bos_token_id=128000,
        )
        == 3
    )
    # Left-padded Llama-style <bos> WITH system header -> after system header
    assert (
        _find_insert_index(
            [0, 128000, 128006, 9125, 128007, 99],
            [0, 1, 1, 1, 1, 1],
            insert_position="system_start",
            system_header_token_ids=[128000, 128006, 9125, 128007],
            bos_token_id=128000,
        )
        == 5
    )

    # CLI `actuator compress compose-prompts` end-to-end (dry-run and real)
    parser = argparse.ArgumentParser()
    compress_cli.add_arguments(parser)
    out_cli = tmp_path / "cli_composed"
    ns = parser.parse_args(["compose-prompts", str(b1), str(b2), "--out", str(out_cli), "--json"])
    assert compress_cli.run(ns) == 0
    assert (out_cli / "bundle_manifest.json").is_file()
    assert load_cartridge_prefix(out_cli).num_prefix_tokens == 512

    # transformers 5.x relocates rope_theta into rope_parameters; disk config.json & in-memory
    # PretrainedConfig.to_dict() must produce identical architecture & base_model fingerprints.
    cfg_disk = {**cfg_qwen, "rope_theta": 1000000}
    cfg_v5_mem = {**cfg_qwen, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}}
    assert compute_base_model_arch_fingerprint(cfg_disk) == compute_base_model_arch_fingerprint(
        cfg_v5_mem
    )
    assert compute_base_model_fingerprint(
        cfg_disk, tokenizer_fingerprint=tok_fp, base_model_revision="rev1"
    ) == compute_base_model_fingerprint(
        cfg_v5_mem, tokenizer_fingerprint=tok_fp, base_model_revision="rev1"
    )


def test_w1b_fix_b_cspd_contract_math_compose_and_pipeline_delivery(tmp_path: Path) -> None:
    """Zero-torch regression coverage for cartridge, soft-prompt composition, and pipeline delivery contracts."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.adapters.specialist.cartridge import (
        _backbone_has_custom_logit_transform,
        _compute_common_causal_span,
        _fill_missing_teacher_targets,
        _resolve_cartridge_config,
        _resolve_teacher_tokenizer_source,
        _verify_cartridge_contract,
        canonical_model_arch_fields,
        compute_base_model_arch_fingerprint,
        compute_base_model_fingerprint,
        compute_tokenizer_fingerprint,
        extract_model_config_dict,
    )
    from actuator.compress.soft_prompt import compose_soft_prompts
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.pipeline import (
        FlowError,
        PipelineResult,
        _attach_receipt_to_bundle,
        _load_specialist_split_rows,
        _run_fast_specialist,
        run_pipeline_recipe,
    )
    from actuator.recipes.schema import ApplianceRecipe
    from actuator.recipes.stages import PipelineRecipe, StageArtifactRef, StepSpec

    # 1. extract_model_config_dict preserves _commit_hash stripped by to_dict(); disk vs live defaults match.
    class _FakeHFConfig:
        _commit_hash = "rev-live-2"
        _name_or_path = "Qwen/Qwen3-4B"

        def to_dict(self) -> dict[str, Any]:
            return {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "tie_word_embeddings": True,
                "max_position_embeddings": 4096,
            }

    live_dict = extract_model_config_dict(SimpleNamespace(config=_FakeHFConfig()))
    assert live_dict["_commit_hash"] == "rev-live-2"

    disk_minimal = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "n_positions": 4096,
    }
    assert canonical_model_arch_fields(disk_minimal) == canonical_model_arch_fields(live_dict)
    assert compute_base_model_arch_fingerprint(disk_minimal) == compute_base_model_arch_fingerprint(
        live_dict
    )

    # Revision mismatch on live config fails closed; unpinned local source mismatch fails closed;
    # bundle_rev=None with tokenizer + pinned target stays symmetric.
    tok_a = SimpleNamespace(
        vocab_size=100, eos_token_id=2, bos_token_id=1, get_vocab=lambda: {"a": 0, "b": 1}, chat_template="tplA"
    )
    tok_b = SimpleNamespace(
        vocab_size=100, eos_token_id=2, bos_token_id=1, get_vocab=lambda: {"a": 0, "c": 1}, chat_template="tplA"
    )
    tok_fp_a = compute_tokenizer_fingerprint(tok_a)
    tok_fp_b = compute_tokenizer_fingerprint(tok_b)
    assert tok_fp_a != tok_fp_b

    fp_pinned = compute_base_model_fingerprint(
        disk_minimal, tokenizer_fingerprint=tok_fp_a, base_model_revision="rev-live-1"
    )
    pinned_cfg = {
        "mode": "rl_expert",
        "base_model": "Qwen/Qwen3-4B",
        "base_model_revision": "rev-live-1",
        "tokenizer_fingerprint": tok_fp_a,
        "base_model_arch_fingerprint": compute_base_model_arch_fingerprint(disk_minimal),
        "base_model_fingerprint": fp_pinned,
        "hidden_size": 128,
    }
    with pytest.raises(ContractMismatch, match="revision"):
        _verify_cartridge_contract(pinned_cfg, model_or_config=SimpleNamespace(config=_FakeHFConfig()), tokenizer=tok_a)
    with pytest.raises(ContractMismatch, match="tokenizer_fingerprint"):
        _verify_cartridge_contract(pinned_cfg, model_or_config=disk_minimal, tokenizer=tok_b)

    from actuator.adapters.specialist.cartridge import compute_model_weights_digest

    fp_unpinned = compute_base_model_fingerprint(
        disk_minimal, tokenizer_fingerprint=tok_fp_a, base_model_revision=None
    )
    dir_a = tmp_path / "local_base_a"
    dir_b = tmp_path / "local_ft_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "config.json").write_text(json.dumps(disk_minimal), encoding="utf-8")
    (dir_b / "config.json").write_text(json.dumps(disk_minimal), encoding="utf-8")
    (dir_a / "model.safetensors").write_bytes(b"WEIGHT_BYTES_AAAA_0000111122223333")
    (dir_b / "model.safetensors").write_bytes(b"WEIGHT_BYTES_BBBB_0000111122223333")
    digest_a = compute_model_weights_digest(dir_a)
    digest_b = compute_model_weights_digest(dir_b)
    assert digest_a is not None and digest_b is not None and digest_a != digest_b

    unpinned_cfg = {
        **pinned_cfg,
        "base_model": str(dir_a),
        "base_model_revision": None,
        "base_model_fingerprint": fp_unpinned,
        "base_model_weights_digest": digest_a,
    }
    _verify_cartridge_contract(unpinned_cfg, model_or_config=dir_a, tokenizer=tok_a)

    # Live model loaded from unpinned local directory (via config._name_or_path) succeeds when weights match!
    class _FakeLocalModelConfig:
        _commit_hash = None
        _name_or_path = str(dir_a)

        def to_dict(self) -> dict[str, Any]:
            return dict(disk_minimal)

    _verify_cartridge_contract(
        unpinned_cfg, model_or_config=SimpleNamespace(config=_FakeLocalModelConfig()), tokenizer=tok_a
    )

    # Missing base_model_weights_digest on EITHER side MUST fail closed!
    unpinned_no_digest = {k: v for k, v in unpinned_cfg.items() if k != "base_model_weights_digest"}
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        _verify_cartridge_contract(unpinned_no_digest, model_or_config=dir_a, tokenizer=tok_a)

    dir_no_weights = tmp_path / "local_no_weights"
    dir_no_weights.mkdir()
    (dir_no_weights / "config.json").write_text(json.dumps(disk_minimal), encoding="utf-8")
    assert compute_model_weights_digest(dir_no_weights) is None
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        _verify_cartridge_contract(
            {**unpinned_cfg, "base_model": str(dir_no_weights)},
            model_or_config=dir_no_weights,
            tokenizer=tok_a,
        )

    # Live model missing BOTH _commit_hash and _name_or_path fails closed!
    class _FakeOpaqueModelConfig:
        _commit_hash = None
        _name_or_path = ""

        def to_dict(self) -> dict[str, Any]:
            return dict(disk_minimal)

    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        _verify_cartridge_contract(
            unpinned_cfg, model_or_config=SimpleNamespace(config=_FakeOpaqueModelConfig()), tokenizer=tok_a
        )
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        _verify_cartridge_contract(
            pinned_cfg, model_or_config=SimpleNamespace(config=_FakeOpaqueModelConfig()), tokenizer=tok_a
        )

    # In-place same-size weight replacement in dir_a MUST be caught by real content SHA-256!
    orig_bytes_a = (dir_a / "model.safetensors").read_bytes()
    swapped_bytes_a = b"WEIGHT_BYTES_AAAA_0000111122223334"  # exact same filename & exact same length!
    assert len(swapped_bytes_a) == len(orig_bytes_a)
    (dir_a / "model.safetensors").write_bytes(swapped_bytes_a)
    try:
        assert compute_model_weights_digest(dir_a) != digest_a
        with pytest.raises(ContractMismatch, match="weights digest mismatch"):
            _verify_cartridge_contract(unpinned_cfg, model_or_config=dir_a, tokenizer=tok_a)
        with pytest.raises(ContractMismatch, match="weights digest mismatch"):
            _verify_cartridge_contract(
                unpinned_cfg, model_or_config=SimpleNamespace(config=_FakeLocalModelConfig()), tokenizer=tok_a
            )
    finally:
        (dir_a / "model.safetensors").write_bytes(orig_bytes_a)

    # Immutable Hub cache snapshot directory (<40-hex>) is recognized as verified revision!
    hub_rev = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    hub_snap = tmp_path / "models--Qwen--Qwen3-4B" / "snapshots" / hub_rev
    hub_snap.mkdir(parents=True)
    (hub_snap / "config.json").write_text(json.dumps(disk_minimal), encoding="utf-8")
    hub_cfg = {
        **pinned_cfg,
        "base_model_revision": hub_rev,
        "base_model_fingerprint": compute_base_model_fingerprint(
            disk_minimal, tokenizer_fingerprint=tok_fp_a, base_model_revision=hub_rev
        ),
    }
    _verify_cartridge_contract(hub_cfg, model_or_config=hub_snap, tokenizer=tok_a)

    # Missing revision on EITHER side MUST fail closed when sources differ!
    with pytest.raises(ContractMismatch, match="unpinned base_model source"):
        _verify_cartridge_contract(
            unpinned_cfg, model_or_config=SimpleNamespace(config=_FakeHFConfig()), tokenizer=tok_a
        )
    with pytest.raises(ContractMismatch, match="unpinned base_model source"):
        _verify_cartridge_contract(pinned_cfg, model_or_config=dir_b, tokenizer=tok_a)
    with pytest.raises(ContractMismatch, match="unpinned base_model source"):
        _verify_cartridge_contract(unpinned_cfg, model_or_config=dir_b, tokenizer=tok_a)

    # compose_soft_prompts unpinned-source checks:
    # - Unpinned bundles with different sources fail closed.
    # - Unpinned bundles from the SAME dir missing base_model_weights_digest fail closed.
    # - Unpinned bundles from the SAME dir with different base_model_weights_digest fail closed.
    # - Unpinned bundles from the SAME dir with matching real base_model_weights_digest compose cleanly!
    unpin_a, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unpin_a",
        weights=np.full((64, 128), 1.0, dtype=np.float32),
        model_cfg=disk_minimal,
        tok_fp=tok_fp_a,
        base_model=str(dir_a),
        revision=None,
        weights_digest=digest_a,
    )
    unpin_b, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unpin_b",
        weights=np.full((64, 128), 2.0, dtype=np.float32),
        model_cfg=disk_minimal,
        tok_fp=tok_fp_a,
        base_model=str(dir_b),
        revision=None,
        weights_digest=digest_b,
    )
    with pytest.raises(ContractMismatch, match="unpinned base_model source"):
        compose_soft_prompts([unpin_a, unpin_b], tmp_path / "bad_unpin_compose")

    unpin_a_nodigest, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unpin_a_nodigest",
        weights=np.full((64, 128), 1.5, dtype=np.float32),
        model_cfg=disk_minimal,
        tok_fp=tok_fp_a,
        base_model=str(dir_a),
        revision=None,
        weights_digest=None,
    )
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        compose_soft_prompts([unpin_a, unpin_a_nodigest], tmp_path / "bad_unpin_nodigest")

    unpin_a_swapped, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unpin_a_swapped",
        weights=np.full((64, 128), 1.5, dtype=np.float32),
        model_cfg=disk_minimal,
        tok_fp=tok_fp_a,
        base_model=str(dir_a),
        revision=None,
        weights_digest=digest_b,
    )
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        compose_soft_prompts([unpin_a, unpin_a_swapped], tmp_path / "bad_unpin_swapped")

    unpin_a2, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unpin_a2",
        weights=np.full((64, 128), 3.0, dtype=np.float32),
        model_cfg=disk_minimal,
        tok_fp=tok_fp_a,
        base_model=str(dir_a),
        revision=None,
        weights_digest=digest_a,
    )
    ok_unpin_cmp = compose_soft_prompts([unpin_a, unpin_a2], tmp_path / "ok_unpin_compose")
    assert ok_unpin_cmp["num_prefix_tokens"] == 128

    # MLA configs omit synthesized `head_dim` altogether so deepseek_v3 (live head_dim=64)
    # and Mistral4 (live head_dim=128) BOTH match disk config.json identically via primitive MLA keys,
    # while non-MLA configs (Llama, Qwen3) preserve standard head_dim identically!
    dsv3_disk = {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "hidden_size": 7168,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
        "kv_lora_rank": 512,
        "max_position_embeddings": 4096,
    }
    dsv3_live = {**dsv3_disk, "head_dim": 64, "tie_word_embeddings": False}
    assert "head_dim" not in canonical_model_arch_fields(dsv3_disk)
    assert "head_dim" not in canonical_model_arch_fields(dsv3_live)
    assert canonical_model_arch_fields(dsv3_disk) == canonical_model_arch_fields(dsv3_live)
    assert compute_base_model_arch_fingerprint(dsv3_disk) == compute_base_model_arch_fingerprint(dsv3_live)

    mistral4_disk = {
        "model_type": "mistral4",
        "architectures": ["Mistral4ForCausalLM"],
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 64,
        "v_head_dim": 64,
        "kv_lora_rank": 256,
        "max_position_embeddings": 32768,
    }
    mistral4_live = {**mistral4_disk, "head_dim": 128, "tie_word_embeddings": False}
    assert "head_dim" not in canonical_model_arch_fields(mistral4_disk)
    assert "head_dim" not in canonical_model_arch_fields(mistral4_live)
    assert canonical_model_arch_fields(mistral4_disk) == canonical_model_arch_fields(mistral4_live)
    assert compute_base_model_arch_fingerprint(mistral4_disk) == compute_base_model_arch_fingerprint(mistral4_live)
    assert compute_base_model_arch_fingerprint(mistral4_disk) != compute_base_model_arch_fingerprint(
        {**mistral4_disk, "kv_lora_rank": 512}
    )

    qwen3_disk = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 40960,
    }
    qwen3_live = {**qwen3_disk, "tie_word_embeddings": True}
    assert canonical_model_arch_fields(qwen3_disk)["head_dim"] == 128
    assert canonical_model_arch_fields(qwen3_disk) == canonical_model_arch_fields(qwen3_live)

    # 2. Common causal span + custom logit transform detection (incl. RecurrentGemma) + logits_to_keep + fail-closed teacher tokenizer.
    from actuator.adapters.specialist.cartridge import (
        _assert_disjoint_split_keys,
        _backbone_supports_logits_to_keep,
        _reconcile_teacher_completions_cache,
    )

    p_span, r_span, eff_ins = _compute_common_causal_span([1, 2, 3, 4], [10, 11, 12, 13], 2, tok_budget=6)
    assert p_span == [1, 2, 3, 4] and r_span == [10, 11] and eff_ins == 2
    with pytest.raises(ActuatorRefusal, match="token budget"):
        _compute_common_causal_span([1, 2], [3], 0, tok_budget=1)

    assert _backbone_has_custom_logit_transform(SimpleNamespace(config=SimpleNamespace(text_config={"final_logit_softcapping": 30.0})))
    assert _backbone_has_custom_logit_transform(SimpleNamespace(config={"logits_soft_cap": 30.0}))
    assert _backbone_has_custom_logit_transform(SimpleNamespace(config={"logit_scale": 0.0625}))
    assert _backbone_has_custom_logit_transform(SimpleNamespace(config={"logits_scaling": 16.0}))
    assert not _backbone_has_custom_logit_transform(SimpleNamespace(config={"logit_scale": 1.0, "logits_scaling": 1.0}))
    assert _backbone_supports_logits_to_keep(SimpleNamespace(forward=lambda inputs_embeds, logits_to_keep=0: None))
    assert not _backbone_supports_logits_to_keep(SimpleNamespace(forward=lambda inputs_embeds, **kw: None))

    adp_dir = tmp_path / "teacher_lora"
    adp_dir.mkdir()
    (adp_dir / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/teacher-base"}), encoding="utf-8")
    tok_src_hub, is_adp_hub, _, used_fb_hub = _resolve_teacher_tokenizer_source("org/teacher-32b", "org/student-4b")
    assert tok_src_hub == "org/teacher-32b" and not is_adp_hub and not used_fb_hub
    tok_src_adp, is_adp, adp_base, used_fb_adp = _resolve_teacher_tokenizer_source(str(adp_dir), "org/student-4b")
    assert tok_src_adp == "org/teacher-base" and is_adp and adp_base == "org/teacher-base" and not used_fb_adp

    # Local standalone teacher missing tokenizer files MUST fail loudly (never fall back to student tokenizer!).
    local_teacher_no_tok = tmp_path / "foreign_teacher_no_tok"
    local_teacher_no_tok.mkdir()
    (local_teacher_no_tok / "config.json").write_text(json.dumps(disk_minimal), encoding="utf-8")
    with pytest.raises(ActuatorRefusal, match="missing tokenizer files"):
        _resolve_teacher_tokenizer_source(str(local_teacher_no_tok), "org/student-4b")
    # Same source as student IS permitted.
    assert _resolve_teacher_tokenizer_source(str(local_teacher_no_tok), str(local_teacher_no_tok))[0] == str(local_teacher_no_tok)

    # 3. Multi-turn chat normalization & cached prompt_messages round-trip + partial target fill.
    mt_rows = normalize_cartridge_rows(
        [
            {
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "content": "ans_one"},
                    {"role": "user", "content": "Q2"},
                    {"role": "assistant", "content": "ans_two"},
                ]
            }
        ]
    )
    assert mt_rows[0]["target"] == "ans_two"
    assert [m["role"] for m in mt_rows[0]["prompt_messages"]] == ["system", "user", "assistant", "user"]
    reloaded = normalize_cartridge_rows(
        [{"prompt": mt_rows[0]["prompt"], "completion": "ans_two", "prompt_messages": mt_rows[0]["prompt_messages"]}]
    )
    assert reloaded[0]["prompt_messages"] == mt_rows[0]["prompt_messages"]

    seen_missing_prompts: list[str] = []

    def _fake_gen(_tm: str, _bm: str, missing_only: list[dict[str, Any]], **_kw: Any) -> list[dict[str, Any]]:
        seen_missing_prompts.extend(str(r["prompt"]) for r in missing_only)
        return [{**dict(r), "target": "generated-target"} for r in missing_only]

    filled = _fill_missing_teacher_targets(
        [
            {"prompt": "p1", "target": "cached-1", "split_key": "k1"},
            {"prompt": "p2", "target": "", "split_key": "k2"},
            {"prompt": "p3", "target": "cached-3", "split_key": "k3"},
        ],
        teacher_model="org/teacher",
        base_model_id="org/student",
        run_dir=tmp_path / "cache_run",
        system_prompt=None,
        enable_thinking=False,
        max_completion_tokens=32,
        temperature=0.0,
        batch_size=2,
        seed=42,
        generator=_fake_gen,
    )
    assert seen_missing_prompts == ["p2"]
    assert [r["target"] for r in filled] == ["cached-1", "generated-target", "cached-3"]

    # Empty teacher completion MUST fail loudly instead of silently shrinking train/eval sets.
    with pytest.raises(ActuatorRefusal, match="empty completion"):
        _fill_missing_teacher_targets(
            [{"prompt": "p1", "target": "", "split_key": "k1"}],
            teacher_model="org/teacher",
            base_model_id="org/student",
            run_dir=tmp_path / "empty_gen_run",
            system_prompt=None,
            enable_thinking=False,
            max_completion_tokens=32,
            temperature=0.0,
            batch_size=1,
            seed=42,
            generator=lambda _tm, _bm, rs, **_kw: [{**dict(r), "target": "   "} for r in rs],
        )

    # Teacher cache reconciliation keeps strictly partition rows (never leaking unseen rows) & overlap guard refuses.
    reconciled = _reconcile_teacher_completions_cache(
        [{"prompt": "train_q", "split_key": "tr1"}],
        [
            {"prompt": "train_q", "completion": "train_a", "split_key": "tr1"},
            {"prompt": "unseen_q", "completion": "unseen_a", "split_key": "un1"},
        ],
        allow_missing_target=False,
    )
    assert len(reconciled) == 1 and reconciled[0]["prompt"] == "train_q" and reconciled[0]["target"] == "train_a"
    with pytest.raises(ActuatorRefusal, match="overlapping split_key"):
        _assert_disjoint_split_keys(
            [{"split_key": "k1"}],
            [{"split_key": "k1"}],
        )

    # 4. Repeated completions from 1 prompt cannot inflate sign-test n_items.
    dup_gate = evaluate_cartridge_ship_gate(
        [2.0] * 8,
        [1.0] * 8,
        group_keys=["same-prompt"] * 8,
        min_eval_items=6,
    )
    assert dup_gate["n_items"] == 1
    assert dup_gate["n_raw_items"] == 8
    assert not dup_gate["certified"]
    assert dup_gate["verdict"] == "inconclusive"

    # 5. _resolve_cartridge_config honors explicit cartridge_tokens and refuses context+system_start.
    rec_tok = ApplianceRecipe.model_validate(
        {
            "model": "Qwen/Qwen3-4B",
            "transform": {
                "kind": "cartridge",
                "dataset": "example:tiny-sft",
                "cartridge_tokens": 96,
                "cartridge": {"mode": "rl_expert"},
            },
            "budget": {"steps": 4},
        }
    )
    assert _resolve_cartridge_config(rec_tok)["num_prefix_tokens"] == 96

    # 6. compose_soft_prompts path safety (aliasing, symlink, non-empty dir) and unknown serving context refusal.
    w1 = np.full((64, 128), 1.0, dtype=np.float32)
    w2 = np.full((64, 128), 2.0, dtype=np.float32)
    b1, _ = _write_synthetic_cspd_bundle(
        tmp_path / "b1", weights=w1, model_cfg=disk_minimal, tok_fp=tok_fp_a, revision="1" * 40
    )
    b2, _ = _write_synthetic_cspd_bundle(
        tmp_path / "b2", weights=w2, model_cfg=disk_minimal, tok_fp=tok_fp_a, revision="1" * 40
    )
    with pytest.raises(ActuatorRefusal, match="overlaps"):
        compose_soft_prompts([b1, b2], b1)
    with pytest.raises(ActuatorRefusal, match="overlaps"):
        compose_soft_prompts([b1, b2], b1 / "nested_out")
    with pytest.raises(ActuatorRefusal, match="overlaps"):
        compose_soft_prompts([b1, b2], tmp_path)
    sym_out = tmp_path / "sym_out"
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    sym_out.symlink_to(real_target)
    with pytest.raises(ActuatorRefusal, match="symlink"):
        compose_soft_prompts([b1, b2], sym_out)
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ActuatorRefusal, match="not empty"):
        compose_soft_prompts([b1, b2], nonempty)

    # Remove max_position_embeddings from bundle configs -> refuse unknown serving context even if max_seq_len is present.
    def _strip_mpe(bundle_d: Path) -> None:
        cfg_p = bundle_d / CARTRIDGE_CONFIG_FILENAME
        c = json.loads(cfg_p.read_text(encoding="utf-8"))
        c.pop("max_position_embeddings", None)
        c["max_seq_len"] = 2048
        cfg_p.write_text(json.dumps(c, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_cartridge_bundle_manifest(
            bundle_d,
            eval_report_filename=None,
            split_manifest_sha256="b" * 64,
            base_model=c["base_model"],
            base_model_revision=c["base_model_revision"],
            tokenizer_fingerprint=c["tokenizer_fingerprint"],
            base_model_fingerprint=c["base_model_fingerprint"],
        )

    b1_nompe, _ = _write_synthetic_cspd_bundle(
        tmp_path / "b1_nompe", weights=w1, model_cfg=disk_minimal, tok_fp=tok_fp_a, revision="1" * 40
    )
    b2_nompe, _ = _write_synthetic_cspd_bundle(
        tmp_path / "b2_nompe", weights=w2, model_cfg=disk_minimal, tok_fp=tok_fp_a, revision="1" * 40
    )
    _strip_mpe(b1_nompe)
    _strip_mpe(b2_nompe)
    with pytest.raises(ActuatorRefusal, match="serving context"):
        compose_soft_prompts([b1_nompe, b2_nompe], tmp_path / "out_nompe")
    # Passing model_config with n_positions + matching revision supplies serving context bound cleanly;
    # omitting revision on model_config fails closed under default verify_contract=True.
    with pytest.raises(ContractMismatch, match="base_model_weights_digest"):
        compose_soft_prompts([b1_nompe, b2_nompe], tmp_path / "out_nomc_rev", model_config=disk_minimal)
    res_mc = compose_soft_prompts(
        [b1_nompe, b2_nompe],
        tmp_path / "out_with_mc",
        model_config={**disk_minimal, "_commit_hash": "1" * 40},
    )
    assert res_mc["max_model_len"] == 4096
    assert res_mc["remaining_context"] == 4096 - 128

    # 7. _attach_receipt_to_bundle preserves flat cartridge manifest & verify_cartridge_bundle passes.
    rcpt = tmp_path / "receipt.json"
    rcpt.write_text(json.dumps({"ok": True}) + "\n", encoding="utf-8")
    _attach_receipt_to_bundle(tmp_path / "out_with_mc", rcpt)
    verified_after = verify_cartridge_bundle(tmp_path / "out_with_mc")
    assert verified_after["has_receipt"] is True
    assert isinstance(verified_after["files"]["receipt.json"], str)

    # 8. _load_specialist_split_rows keeps BOTH dev.jsonl and unseen.jsonl strictly out of train_rows.
    from actuator.data.rows import SPLIT_SCHEMA

    split_dir = tmp_path / "presplit"
    split_dir.mkdir()
    (split_dir / "train.jsonl").write_text('{"prompt":"p1","completion":"c1"}\n', encoding="utf-8")
    (split_dir / "dev.jsonl").write_text('{"prompt":"p_dev","completion":"c_dev"}\n', encoding="utf-8")
    (split_dir / "unseen.jsonl").write_text('{"prompt":"p_unseen","completion":"c_unseen"}\n', encoding="utf-8")
    (split_dir / "split.json").write_text(
        json.dumps({"schema": SPLIT_SCHEMA, "shape": "prompt-completion", "train": [0], "dev": [1], "unseen": [2]}),
        encoding="utf-8",
    )
    rec_split = ApplianceRecipe.model_validate(
        {
            "model": "Qwen/Qwen3-4B",
            "transform": {"kind": "cartridge", "dataset": str(split_dir / "train.jsonl"), "cartridge": {"mode": "rl_expert"}},
            "budget": {"steps": 4},
        }
    )
    tr_part, ho_part = _load_specialist_split_rows(rec_split)
    assert len(tr_part) == 1 and tr_part[0]["prompt"] == "p1"
    assert ho_part is not None and len(ho_part) == 1 and ho_part[0]["prompt"] == "p_unseen"

    # 9. Missing eval measurements (None NLL) omit numeric GateCheck instead of coercing to 0.0.
    empty_sg = evaluate_cartridge_ship_gate([], [])
    empty_sg.update({"metric": "length_normalized_nll", "base_nll": None, "cartridge_nll": None})
    fake_bundle = tmp_path / "empty_eval_run" / "cartridge_bundle"
    _write_synthetic_cspd_bundle(fake_bundle, weights=w1, model_cfg=disk_minimal, tok_fp=tok_fp_a, revision="1" * 40)
    fake_msha = verify_cartridge_bundle(fake_bundle)["manifest_sha256"]
    fake_res = SpecialistRunResult(
        kind="cartridge",
        output_dir=fake_bundle,
        bundle_dir=fake_bundle,
        bundle_manifest_sha256=fake_msha,
        artifact_kind="cartridge_bundle",
        steps_completed=4,
        train_loss=0.5,
        elapsed_seconds=0.1,
        eval_report={"base_nll": None, "cartridge_nll": None, "ship_gate": empty_sg},
        training_summary={"steps_completed": 4},
        ship_gate_summary=empty_sg,
    )
    with patch("actuator.adapters.specialist.run_specialist_recipe", return_value=fake_res):
        pipe_res = _run_fast_specialist(
            rec_split, run_dir=tmp_path / "empty_eval_run", split_advisory=None, verbose=False
        )
    assert pipe_res.receipt["ship_gate"]["checks"] == []

    # 10. Pipeline: soft_prompt_compose combines step.inputs + config.bundles, fails on unresolved input,
    #     export step preserves cartridge_bundle, and parent receipt counts config-only cartridge steps.
    def _stub_step_exec(compiled_recipe: ApplianceRecipe, *, out_dir: Path, **_kw: Any) -> PipelineResult:
        out_b = out_dir / "cartridge_bundle"
        _write_synthetic_cspd_bundle(out_b, weights=w1, model_cfg=disk_minimal, tok_fp=tok_fp_a, revision="1" * 40)
        rpath = out_dir / "receipt.json"
        rpath.write_text("{}\n", encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="improved",
            receipt_path=rpath,
            artifact_path=out_b,
            exit_code=0,
            receipt={},
        )

    combo_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="p1",
                kind="cartridge",
                config={"dataset": "example:tiny-sft", "mode": "rl_expert", "steps": 200},
            ),
            StepSpec(
                id="cmp",
                kind="soft_prompt_compose",
                inputs={"e1": StageArtifactRef(from_step="p1", artifact="cartridge_bundle")},
                config={"bundles": [str(b2)], "min_remaining_context": 512},
            ),
            StepSpec(
                id="exp",
                kind="export",
                inputs={"bundle": StageArtifactRef(from_step="cmp", artifact="cartridge_bundle")},
                config={"format": "bundle"},
            ),
        ),
    )
    run_out = tmp_path / "combo_run"
    combo_res = run_pipeline_recipe(combo_pipe, out_dir=run_out, step_executor=_stub_step_exec)
    assert combo_res.exit_code == 0
    assert combo_res.artifact_path is not None
    assert load_cartridge_prefix(combo_res.artifact_path).num_prefix_tokens == 128
    assert combo_res.receipt["traded"]["budget_steps"] == 200

    # Disabled/unresolved soft_prompt_compose input MUST fail upfront BEFORE executing p1!
    executed_steps: list[str] = []

    def _counting_stub(compiled_recipe: ApplianceRecipe, *, out_dir: Path, **_kw: Any) -> PipelineResult:
        executed_steps.append(out_dir.name)
        return _stub_step_exec(compiled_recipe, out_dir=out_dir)

    unresolved_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="p1", kind="cartridge", config={"dataset": "example:tiny-sft", "mode": "rl_expert", "steps": 10}),
            StepSpec(id="p2", kind="cartridge", enabled=False, config={"dataset": "example:tiny-sft", "mode": "rl_expert", "steps": 10}),
            StepSpec(
                id="cmp",
                kind="soft_prompt_compose",
                inputs={
                    "e1": StageArtifactRef(from_step="p1", artifact="cartridge_bundle"),
                    "e2": StageArtifactRef(from_step="p2", artifact="cartridge_bundle"),
                },
                config={"bundles": [str(b2)]},
            ),
        ),
    )
    with pytest.raises(ActuatorRefusal, match="disabled"):
        run_pipeline_recipe(unresolved_pipe, out_dir=tmp_path / "unresolved_run", step_executor=_counting_stub)
    assert executed_steps == []

    # Export step resolves explicit literal input C (NOT latest_cartridge_path A+B), refuses torchao,
    # and fails loudly when no input artifact exists!
    b3_c, _ = _write_synthetic_cspd_bundle(
        tmp_path / "bundle_c",
        weights=np.full((32, 128), 3.0, dtype=np.float32),
        model_cfg=disk_minimal,
        tok_fp=tok_fp_a,
        revision="rev-1",
    )
    lit_export_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="p1", kind="cartridge", config={"dataset": "example:tiny-sft", "mode": "rl_expert", "steps": "25"}),
            StepSpec(
                id="cmp",
                kind="soft_prompt_compose",
                inputs={"e1": StageArtifactRef(from_step="p1", artifact="cartridge_bundle")},
                config={"bundles": [str(b2)], "min_remaining_context": 512},
            ),
            StepSpec(
                id="exp_c",
                kind="export",
                inputs={"bundle": str(b3_c)},
                config={"format": "bundle"},
            ),
        ),
    )
    lit_res = run_pipeline_recipe(lit_export_pipe, out_dir=tmp_path / "lit_export_run", step_executor=_stub_step_exec)
    assert lit_res.artifact_path is not None
    # Delivered C (32 tokens), NOT composed A+B (128 tokens)!
    assert load_cartridge_prefix(lit_res.artifact_path).num_prefix_tokens == 32
    # Quoted "25" step count counted accurately in parent receipt!
    assert lit_res.receipt["traded"]["budget_steps"] == 25

    # Nested transform.cartridge.steps overrides budget.steps AND omitted steps uses mode default (200).
    budget_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="override_steps",
                kind="cartridge",
                recipe={
                    "model": "Qwen/Qwen3-4B",
                    "transform": {
                        "kind": "cartridge",
                        "dataset": "example:tiny-sft",
                        "cartridge": {"mode": "rl_expert", "steps": 77},
                    },
                    "budget": {"steps": 10},
                },
            ),
            StepSpec(
                id="default_steps",
                kind="cartridge",
                config={"dataset": "example:tiny-sft", "mode": "rl_expert"},
            ),
        ),
    )
    b_res = run_pipeline_recipe(budget_pipe, out_dir=tmp_path / "budget_acct_run", step_executor=_stub_step_exec)
    assert b_res.receipt["traded"]["budget_steps"] == 277

    # Export step with no prior artifact MUST fail loudly (never report ok with None!).
    no_art_export = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(StepSpec(id="exp_none", kind="export", config={"format": "bundle"}),),
    )
    with pytest.raises(FlowError, match="no resolved input artifact"):
        run_pipeline_recipe(no_art_export, out_dir=tmp_path / "no_art_run", step_executor=_stub_step_exec)

    # Export step with format: torchao on cartridge MUST refuse loudly!
    torchao_export = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="exp_tao", kind="export", inputs={"bundle": str(b3_c)}, config={"format": "torchao"}),
        ),
    )
    with pytest.raises(ActuatorRefusal, match="torchao"):
        run_pipeline_recipe(torchao_export, out_dir=tmp_path / "tao_run", step_executor=_stub_step_exec)

    # eval_mode == "none" skips explicit heldout_rows completely (both rl_expert & context modes).
    from actuator.adapters.specialist.cartridge import run_cartridge_recipe

    fake_torch_mod = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace()))
    fake_st_mod = SimpleNamespace(torch=SimpleNamespace())
    for mode_name, extra_cfg in (
        ("rl_expert", {"mode": "rl_expert"}),
        ("context", {"mode": "context", "context_text": "hello world"}),
    ):
        rec_no_eval = SimpleNamespace(
            model="Qwen/Qwen3-4B",
            run=SimpleNamespace(seed=42),
            transform=SimpleNamespace(kind="cartridge", cartridge=extra_cfg),
            training=None,
            budget=SimpleNamespace(steps=2),
            eval=SimpleNamespace(strict_gate=False),
        )
        with (
            patch.dict(sys.modules, {"torch": fake_torch_mod, "torch.nn": fake_torch_mod.nn, "torch.nn.functional": fake_torch_mod.nn.functional, "safetensors": fake_st_mod, "safetensors.torch": fake_st_mod.torch}),
            pytest.raises(RuntimeError, match="REACHED_BACKBONE"),
        ):
            run_cartridge_recipe(
                rec_no_eval,
                rows=[{"prompt": "Q1", "completion": "ans_one"}],
                heldout_rows=[{"invalid_unnormalized_row": True}],
                run_dir=tmp_path / f"noeval_{mode_name}",
                output_dir=tmp_path / f"noeval_{mode_name}" / "bundle",
                eval_mode="none",
                backbone_loader=lambda _m: (_ for _ in ()).throw(RuntimeError("REACHED_BACKBONE")),
            )


def test_w1b_r3_convergence_cache_exact_no_eval_steps_and_merged_export(tmp_path: Path) -> None:
    """Regression coverage for exact teacher cache matching, --no-eval unseen isolation, effective cartridge steps, and merged export."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.adapters.specialist.cartridge import (
        _assert_disjoint_split_keys,
        _reconcile_teacher_completions_cache,
        _resolve_cartridge_config,
        resolve_effective_cartridge_steps,
    )
    from actuator.data.rows import SPLIT_SCHEMA
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.pipeline import (
        PipelineResult,
        _load_specialist_split_rows,
        _run_specialist_no_eval,
        run_pipeline_recipe,
    )
    from actuator.recipes.schema import ApplianceRecipe
    from actuator.recipes.stages import PipelineRecipe, StageArtifactRef, StepSpec

    # 1. Exact (split_key, canonical_prompt_identity) cache matching — ZERO fallback!
    #    Q2 sharing split_key="grp1" with Q1 MUST NOT steal Q1's cached completion.
    with pytest.raises(ActuatorRefusal, match="missing cached completions"):
        _reconcile_teacher_completions_cache(
            [{"prompt": "Q2", "split_key": "grp1"}],
            [{"prompt": "Q1", "completion": "ans_one", "split_key": "grp1"}],
            allow_missing_target=False,
        )
    #    Same prompt under a different split_key (train vs unseen) MUST NOT steal unseen's completion.
    with pytest.raises(ActuatorRefusal, match="missing cached completions"):
        _reconcile_teacher_completions_cache(
            [{"prompt": "Q1", "split_key": "train_k"}],
            [{"prompt": "Q1", "completion": "unseen_ans_one", "split_key": "unseen_k"}],
            allow_missing_target=False,
        )
    #    Distinct system prompts or multi-turn histories sharing split_key MUST NOT collide.
    with pytest.raises(ActuatorRefusal, match="missing cached completions"):
        _reconcile_teacher_completions_cache(
            [{"prompt": "Q1", "system": "SysB", "split_key": "g1"}],
            [{"prompt": "Q1", "system": "SysA", "completion": "A_sysA", "split_key": "g1"}],
            allow_missing_target=False,
        )
    #    Unmatched entries stay empty when allow_missing_target=True (routed to teacher generation).
    partial = _reconcile_teacher_completions_cache(
        [
            {"prompt": "Q1", "split_key": "grp1"},
            {"prompt": "Q2", "split_key": "grp1"},
        ],
        [{"prompt": "Q1", "completion": "ans_one", "split_key": "grp1"}],
        allow_missing_target=True,
    )
    assert [r["target"] for r in partial] == ["ans_one", ""]

    #    Repeated multi-sample rows for the same exact (split_key, prompt_id) preserve order!
    multi = _reconcile_teacher_completions_cache(
        [
            {"prompt": "Q1", "split_key": "grp1"},
            {"prompt": "Q1", "split_key": "grp1"},
        ],
        [
            {"prompt": "Q1", "completion": "sample_1", "split_key": "grp1"},
            {"prompt": "Q1", "completion": "sample_2", "split_key": "grp1"},
        ],
        allow_missing_target=False,
    )
    assert [r["target"] for r in multi] == ["sample_1", "sample_2"]

    #    _assert_disjoint_split_keys refuses BOTH split_key overlap AND canonical prompt overlap
    #    (even under different split_keys or single-turn messages vs prompt representation)!
    with pytest.raises(ActuatorRefusal) as exc_prompt:
        _assert_disjoint_split_keys(
            [{"prompt": "Solve 2 + 2", "split_key": "tr_1"}],
            [{"prompt": "Solve   2 + 2", "split_key": "un_9"}],
        )
    assert exc_prompt.value.code == "data_leakage"

    with pytest.raises(ActuatorRefusal) as exc_msg:
        _assert_disjoint_split_keys(
            [{"prompt_messages": [{"role": "user", "content": "Solve 2+2"}], "split_key": "tr_1"}],
            [{"prompt": "Solve 2+2", "split_key": "un_9"}],
        )
    assert exc_msg.value.code == "data_leakage"

    #    Truly disjoint split_key + prompt passes cleanly.
    _assert_disjoint_split_keys(
        [{"prompt": "Q_train", "split_key": "tr_1"}],
        [{"prompt": "Q_unseen", "split_key": "un_1"}],
    )

    # 2. --no-eval MUST NEVER open or parse unseen.jsonl!
    no_eval_split = tmp_path / "corrupt_unseen_split"
    no_eval_split.mkdir()
    (no_eval_split / "train.jsonl").write_text('{"prompt":"Q_tr","completion":"A_tr"}\n', encoding="utf-8")
    (no_eval_split / "dev.jsonl").write_text('{"prompt":"Q_dev","completion":"A_dev"}\n', encoding="utf-8")
    # Deliberately invalid JSON in unseen.jsonl — reading it would crash immediately!
    (no_eval_split / "unseen.jsonl").write_text("<<<NOT_VALID_JSON>>>\n", encoding="utf-8")
    (no_eval_split / "split.json").write_text(
        json.dumps({"schema": SPLIT_SCHEMA, "shape": "prompt-completion", "train": [0], "dev": [1], "unseen": [2]}),
        encoding="utf-8",
    )
    rec_noeval_split = ApplianceRecipe.model_validate(
        {
            "model": "Qwen/Qwen3-4B",
            "transform": {
                "kind": "cartridge",
                "dataset": str(no_eval_split / "train.jsonl"),
                "cartridge": {"mode": "rl_expert"},
            },
            "budget": {"steps": 4},
        }
    )
    tr_only, ho_none = _load_specialist_split_rows(rec_noeval_split, load_heldout=False)
    assert len(tr_only) == 1 and tr_only[0]["prompt"] == "Q_tr"
    assert ho_none is None
    with pytest.raises(ValueError):
        _load_specialist_split_rows(rec_noeval_split, load_heldout=True)

    # Also prove _run_specialist_no_eval succeeds without opening unseen.jsonl!
    fake_bundle = tmp_path / "noeval_run" / "cartridge_bundle"
    tok_fp = "f" * 64
    disk_cfg = {
        "model_type": "llama",
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 2048,
    }
    _write_synthetic_cspd_bundle(
        fake_bundle,
        weights=np.zeros((8, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        revision="rev-noeval",
    )
    msha = verify_cartridge_bundle(fake_bundle)["manifest_sha256"]
    stub_spec_res = SpecialistRunResult(
        kind="cartridge",
        output_dir=fake_bundle,
        bundle_dir=fake_bundle,
        bundle_manifest_sha256=msha,
        artifact_kind="cartridge_bundle",
        steps_completed=4,
        train_loss=0.1,
        elapsed_seconds=0.1,
        eval_report={},
        training_summary={"steps_completed": 4},
        ship_gate_summary=None,
    )
    with (
        patch("actuator.recipes.pipeline.download_phase", return_value=None),
        patch("actuator.adapters.specialist.run_specialist_recipe", return_value=stub_spec_res) as mock_spec,
    ):
        no_eval_res = _run_specialist_no_eval(
            rec_noeval_split, run_dir=tmp_path / "noeval_run", verbose=False
        )
    assert no_eval_res.exit_code == 0
    assert "heldout_rows" not in mock_spec.call_args.kwargs

    # 3. Single source of truth resolve_effective_cartridge_steps across cartridge & pipeline receipt!
    rec_ta_wins = SimpleNamespace(
        transform=SimpleNamespace(kind="cartridge", cartridge={"mode": "rl_expert", "steps": 77}),
        trainer_args={"steps": "33"},
        budget=SimpleNamespace(steps=10),
    )
    assert resolve_effective_cartridge_steps(rec_ta_wins) == 33
    assert _resolve_cartridge_config(rec_ta_wins)["steps"] == 33

    rec_cart_wins = SimpleNamespace(
        transform=SimpleNamespace(kind="cartridge", cartridge={"mode": "rl_expert", "steps": 77}),
        trainer_args={},
        budget=SimpleNamespace(steps=10),
    )
    assert resolve_effective_cartridge_steps(rec_cart_wins) == 77
    assert _resolve_cartridge_config(rec_cart_wins)["steps"] == 77

    def _stub_cart_exec(compiled_recipe: ApplianceRecipe, *, out_dir: Path, **_kw: Any) -> PipelineResult:
        out_b = out_dir / "cartridge_bundle"
        _write_synthetic_cspd_bundle(
            out_b,
            weights=np.zeros((8, 16), dtype=np.float32),
            model_cfg=disk_cfg,
            tok_fp=tok_fp,
            revision="rev-steps",
        )
        rpath = out_dir / "receipt.json"
        rpath.write_text("{}\n", encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="improved",
            receipt_path=rpath,
            artifact_path=out_b,
            exit_code=0,
            receipt={},
        )

    ta_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="ta_override",
                kind="cartridge",
                recipe={
                    "model": "Qwen/Qwen3-4B",
                    "transform": {
                        "kind": "cartridge",
                        "dataset": "example:tiny-sft",
                        "cartridge": {"mode": "rl_expert", "steps": 77},
                    },
                    "trainer_args": {"steps": "33"},
                    "budget": {"steps": 10},
                },
            ),
        ),
    )
    ta_pipe_res = run_pipeline_recipe(ta_pipe, out_dir=tmp_path / "ta_steps_run", step_executor=_stub_cart_exec)
    assert ta_pipe_res.receipt["traded"]["budget_steps"] == 33

    # 4. Pipeline export step preserves resolved artifact kind ("merged" vs "adapter")!
    def _stub_merged_exec(compiled_recipe: ApplianceRecipe, *, out_dir: Path, **_kw: Any) -> PipelineResult:
        merged_dir = out_dir / "export-native"
        merged_dir.mkdir(parents=True, exist_ok=True)
        (merged_dir / "config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
        (merged_dir / "model.safetensors").write_bytes(b"FAKE_MERGED_MODEL")
        rpath = out_dir / "receipt.json"
        rpath.write_text("{}\n", encoding="utf-8")
        return PipelineResult(
            run_dir=out_dir,
            verdict="improved",
            receipt_path=rpath,
            artifact_path=merged_dir,
            exit_code=0,
            receipt={},
        )

    merged_export_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="train_full",
                kind="sft",
                recipe={
                    "model": "Qwen/Qwen3-4B",
                    "lora": None,
                    "export_mode": "merged",
                    "transform": {"kind": "sft", "dataset": "example:tiny-sft"},
                    "budget": {"steps": 2},
                },
            ),
            StepSpec(
                id="exp_merged",
                kind="export",
                inputs={"model": StageArtifactRef(from_step="train_full", artifact="merged")},
                config={"format": "merged"},
            ),
        ),
    )
    merged_res = run_pipeline_recipe(
        merged_export_pipe, out_dir=tmp_path / "merged_export_run", step_executor=_stub_merged_exec
    )
    assert merged_res.exit_code == 0
    assert merged_res.receipt["export"]["mode"] == "merged"
    assert merged_res.artifact_path is not None and merged_res.artifact_path.name == "export-native"
    exp_step_doc = next(s for s in merged_res.receipt["pipeline_steps"] if s["step_id"] == "exp_merged")
    assert exp_step_doc["artifact_kind"] == "merged"

    # Bare literal merged model dir (config.json, no adapter_config.json) -> registered as "merged"!
    lit_merged_dir = tmp_path / "literal_merged_model"
    lit_merged_dir.mkdir()
    (lit_merged_dir / "config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
    lit_merged_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="exp_lit_merged",
                kind="export",
                inputs={"model": str(lit_merged_dir)},
                config={"format": "merged"},
            ),
        ),
    )
    lit_merged_res = run_pipeline_recipe(
        lit_merged_pipe, out_dir=tmp_path / "lit_merged_run", step_executor=_stub_merged_exec
    )
    assert lit_merged_res.receipt["export"]["mode"] == "merged"
    assert lit_merged_res.artifact_path is not None and lit_merged_res.artifact_path.name == "export-native"

    # Bare literal adapter dir (adapter_config.json) -> registered as "adapter"!
    lit_adapter_dir = tmp_path / "literal_adapter"
    lit_adapter_dir.mkdir()
    (lit_adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    lit_adapter_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(
                id="exp_lit_adp",
                kind="export",
                inputs={"model": str(lit_adapter_dir)},
                config={"format": "adapter"},
            ),
        ),
    )
    lit_adp_res = run_pipeline_recipe(
        lit_adapter_pipe, out_dir=tmp_path / "lit_adp_run", step_executor=_stub_merged_exec
    )
    assert lit_adp_res.receipt["export"]["mode"] == "adapter"
    assert lit_adp_res.artifact_path is not None and lit_adp_res.artifact_path.name == "export-adapter"


def test_w1b_r4_final_convergence_all_7_items(tmp_path: Path) -> None:
    """Regression coverage for weight digest anti-spoofing, union-find splits, FIFO cache replay, step refs, and --no-eval isolation."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import actuator.adapters.specialist.cartridge as cart_mod
    from actuator.adapters.specialist.cartridge import (
        _assert_disjoint_split_keys,
        _connected_split_group_keys,
        _reconcile_teacher_completions_cache,
        _verify_cartridge_contract,
        compute_base_model_arch_fingerprint,
        compute_base_model_fingerprint,
        compute_model_weights_digest,
        compute_tokenizer_fingerprint,
    )
    from actuator.adapters.specialist.policy import group_split_indices
    from actuator.cli._main import main as cli_main
    from actuator.data.rows import SPLIT_SCHEMA
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.pipeline import PipelineResult, outside_calls, run_pipeline_recipe
    from actuator.recipes.schema import ApplianceRecipe
    from actuator.recipes.stages import PipelineRecipe, StepSpec

    disk_cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 4096,
    }
    tok = SimpleNamespace(
        vocab_size=100, eos_token_id=2, bos_token_id=1, get_vocab=lambda: {"a": 0, "b": 1}, chat_template="tpl"
    )
    tok_fp = compute_tokenizer_fingerprint(tok)

    # 1a. Never trust spoofed config.base_model_weights_digest when real local shards exist!
    local_dir = tmp_path / "spoof_ckpt"
    local_dir.mkdir()
    (local_dir / "model.safetensors").write_bytes(b"ORIGINAL_WEIGHTS_12345678")
    real_digest = compute_model_weights_digest(local_dir)
    assert real_digest is not None
    # Replace weights in-place AND inject old digest into config.json to attempt spoofing!
    (local_dir / "model.safetensors").write_bytes(b"TAMPERED_WEIGHTS_12345678")
    (local_dir / "config.json").write_text(
        json.dumps({**disk_cfg, "base_model_weights_digest": real_digest}), encoding="utf-8"
    )
    bundle_cfg_unpin = {
        "mode": "rl_expert",
        "base_model": str(local_dir),
        "base_model_revision": None,
        "tokenizer_fingerprint": tok_fp,
        "base_model_arch_fingerprint": compute_base_model_arch_fingerprint(disk_cfg),
        "base_model_fingerprint": compute_base_model_fingerprint(
            disk_cfg, tokenizer_fingerprint=tok_fp, base_model_revision=None
        ),
        "base_model_weights_digest": real_digest,
        "hidden_size": 16,
    }
    with pytest.raises(ContractMismatch, match="weights digest mismatch"):
        _verify_cartridge_contract(bundle_cfg_unpin, model_or_config=local_dir, tokenizer=tok)

    # 1b. Symlinked shards into external blobs/ are hashed completely; missing indexed shard raises ContractMismatch!
    blobs = tmp_path / "hf_blobs"
    snap_ckpt = tmp_path / "hf_local_ckpt"
    blobs.mkdir()
    (snap_ckpt / "shards").mkdir(parents=True)
    blob1 = blobs / "sha256_blob1"
    blob2 = blobs / "sha256_blob2"
    blob1.write_bytes(b"BLOB_SHARD_ONE_BYTES")
    blob2.write_bytes(b"BLOB_SHARD_TWO_BYTES")
    (snap_ckpt / "shards" / "model-00001-of-00002.safetensors").symlink_to(blob1)
    (snap_ckpt / "shards" / "model-00002-of-00002.safetensors").symlink_to(blob2)
    (snap_ckpt / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layer.0.weight": "shards/model-00001-of-00002.safetensors",
                    "layer.1.weight": "shards/model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    d_sym_1 = compute_model_weights_digest(snap_ckpt)
    assert d_sym_1 is not None
    # Mutating external blob target MUST change the digest (proving symlinks into blobs/ are followed and hashed!).
    blob2.write_bytes(b"BLOB_SHARD_TWO_MUTAT")
    d_sym_2 = compute_model_weights_digest(snap_ckpt)
    assert d_sym_2 is not None and d_sym_2 != d_sym_1
    # Removing one indexed shard MUST fail loudly with ContractMismatch (NEVER produce a partial digest!).
    (snap_ckpt / "shards" / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(ContractMismatch, match="missing or unreadable"):
        compute_model_weights_digest(snap_ckpt)

    # 1c. Lazy digest (0 disk hashes when matching immutable 40-hex revisions) + per-model serving cache!
    hub_rev = "deadbeef0123456789abcdef0123456789abcdef"
    hub_dir = tmp_path / "models--Qwen--Qwen3-4B" / "snapshots" / hub_rev
    hub_dir.mkdir(parents=True)
    (hub_dir / "config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
    (hub_dir / "model.safetensors").write_bytes(b"HUB_SNAPSHOT_SHARD")
    hub_cfg = {
        **bundle_cfg_unpin,
        "base_model": "Qwen/Qwen3-4B",
        "base_model_revision": hub_rev,
        "base_model_fingerprint": compute_base_model_fingerprint(
            disk_cfg, tokenizer_fingerprint=tok_fp, base_model_revision=hub_rev
        ),
    }
    hub_cfg.pop("base_model_weights_digest", None)
    with patch.object(
        cart_mod, "compute_model_weights_digest", wraps=compute_model_weights_digest
    ) as spy_digest:
        _verify_cartridge_contract(hub_cfg, model_or_config=hub_dir, tokenizer=tok)
        assert spy_digest.call_count == 0

    # Per-model serving cache: load_cartridge_prefix(unpin_bundle, model=m) + repeated prepare_inputs_embeds
    # hashes local shards ONCE total (not on every forward call!).
    cache_ckpt = tmp_path / "cache_local_ckpt"
    cache_ckpt.mkdir()
    (cache_ckpt / "config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
    (cache_ckpt / "model.safetensors").write_bytes(b"CACHE_CKPT_WEIGHTS")
    cache_digest = compute_model_weights_digest(cache_ckpt)
    assert cache_digest is not None
    cache_bundle, _ = _write_synthetic_cspd_bundle(
        tmp_path / "cache_bundle",
        weights=np.ones((4, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model=str(cache_ckpt),
        revision=None,
        weights_digest=cache_digest,
        insert_position="prepend",
        mode="context",
    )

    class _FakeTorchTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.dtype = "float32"
            self.device = "cpu"

        def to(self, **kw: Any) -> _FakeTorchTensor:
            return self

        def unsqueeze(self, dim: int) -> _FakeTorchTensor:
            return _FakeTorchTensor((1, *self.shape))

        def expand(self, bsz: int, *rest: int) -> _FakeTorchTensor:
            return _FakeTorchTensor((bsz, *self.shape))

    fake_torch_serving = SimpleNamespace(
        Tensor=_FakeTorchTensor,
        long="long",
        from_numpy=lambda arr: _FakeTorchTensor(tuple(arr.shape)),
        ones=lambda shape, **kw: _FakeTorchTensor(tuple(shape)),
        cat=lambda parts, dim=1: _FakeTorchTensor((parts[0].shape[0], sum(p.shape[dim] for p in parts), parts[0].shape[-1]) if len(parts[0].shape) == 3 else (parts[0].shape[0], sum(p.shape[dim] for p in parts))),
    )

    class _FakeLiveModelCfg:
        _commit_hash = None
        _name_or_path = str(cache_ckpt)

        def to_dict(self) -> dict[str, Any]:
            return dict(disk_cfg)

    class _FakeLiveModel:
        def __init__(self) -> None:
            self.config = _FakeLiveModelCfg()
            self._emb = SimpleNamespace(
                weight=_FakeTorchTensor((100, 16)),
                __call__=lambda ids: _FakeTorchTensor((1, 3, 16)),
            )

        def get_input_embeddings(self) -> Any:
            return SimpleNamespace(
                weight=_FakeTorchTensor((100, 16)),
                __call__=lambda ids: _FakeTorchTensor((1, 3, 16)),
            )

    class _CallableEmb:
        weight = _FakeTorchTensor((100, 16))

        def __call__(self, ids: Any) -> _FakeTorchTensor:
            return _FakeTorchTensor((1, 3, 16))

    live_m = _FakeLiveModel()
    live_m.get_input_embeddings = lambda: _CallableEmb()  # type: ignore[method-assign]

    with (
        patch.dict(sys.modules, {"torch": fake_torch_serving}),
        patch.object(
            cart_mod, "compute_model_weights_digest", wraps=compute_model_weights_digest
        ) as spy_serve,
    ):
        loaded_prefix = load_cartridge_prefix(cache_bundle, model=live_m, tokenizer=tok)
        assert spy_serve.call_count == 1
        for _ in range(5):
            loaded_prefix.prepare_inputs_embeds(live_m, _FakeTorchTensor((1, 3)), tokenizer=tok)
        # Cached per (model, config, tokenizer): still exactly 1 digest call across 5 forward passes!
        assert spy_serve.call_count == 1

    # 2. Automatic split union-find groups BOTH split_key AND canonical prompt identity!
    dup_prompt_rows = [
        {"prompt": "Same Q", "target": "ans_one", "split_key": "k_alpha"},
        {"prompt": "Same   Q", "target": "ans_two", "split_key": "k_beta"},
        {"prompt": "Linked via k_beta", "target": "ans_three", "split_key": "k_beta"},
        *[
            {"prompt": f"Unique Q {i}", "target": f"Ans {i}", "split_key": f"k_u_{i}"}
            for i in range(10)
        ],
    ]
    comp_keys = _connected_split_group_keys(dup_prompt_rows)
    # Rows 0, 1 (same prompt, different split_keys) AND row 2 (linked transitively via k_beta) share ONE component!
    assert comp_keys[0] == comp_keys[1] == comp_keys[2]
    assert len(set(comp_keys[3:])) == 10
    for seed_v in range(10):
        sp = group_split_indices(comp_keys, seed=seed_v, select_fraction=0.0, report_fraction=0.3)
        tr_r = [dup_prompt_rows[i] for i in sp["train"]]
        rp_r = [dup_prompt_rows[i] for i in sp["report"]]
        _assert_disjoint_split_keys(tr_r, rp_r)

    # 3. FIFO cache replay consumes already-populated targets before filling missing rows!
    replayed = _reconcile_teacher_completions_cache(
        [
            {"prompt": "Q1", "completion": "ans_one", "split_key": "g1"},
            {"prompt": "Q1", "split_key": "g1"},
        ],
        [
            {"prompt": "Q1", "completion": "ans_one", "split_key": "g1"},
            {"prompt": "Q1", "completion": "ans_two", "split_key": "g1"},
        ],
        allow_missing_target=False,
    )
    assert [r["target"] for r in replayed] == ["ans_one", "ans_two"]

    replayed_rev = _reconcile_teacher_completions_cache(
        [
            {"prompt": "Q1", "split_key": "g1"},
            {"prompt": "Q1", "completion": "ans_two", "split_key": "g1"},
        ],
        [
            {"prompt": "Q1", "completion": "ans_one", "split_key": "g1"},
            {"prompt": "Q1", "completion": "ans_two", "split_key": "g1"},
        ],
        allow_missing_target=False,
    )
    assert [r["target"] for r in replayed_rev] == ["ans_one", "ans_two"]

    with pytest.raises(ActuatorRefusal, match="missing cached completions"):
        _reconcile_teacher_completions_cache(
            [
                {"prompt": "Q1", "completion": "ans_one", "split_key": "g1"},
                {"prompt": "Q1", "split_key": "g1"},
            ],
            [{"prompt": "Q1", "completion": "ans_one", "split_key": "g1"}],
            allow_missing_target=False,
        )

    # 4. Pipeline soft_prompt_compose executes "$step.cartridge_bundle" & "$step" identically to preflight!
    b_p1 = tmp_path / "b_p1"
    b_p2 = tmp_path / "b_p2"
    _write_synthetic_cspd_bundle(b_p1, weights=np.ones((32, 16), dtype=np.float32), model_cfg=disk_cfg, tok_fp=tok_fp, revision="d" * 40)
    _write_synthetic_cspd_bundle(b_p2, weights=np.full((32, 16), 2.0, dtype=np.float32), model_cfg=disk_cfg, tok_fp=tok_fp, revision="d" * 40)

    def _stub_dollar_exec(compiled_recipe: ApplianceRecipe, *, out_dir: Path, **_kw: Any) -> PipelineResult:
        out_b = out_dir / "cartridge_bundle"
        w = np.ones((32, 16), dtype=np.float32) if "p1" in out_dir.name else np.full((32, 16), 2.0, dtype=np.float32)
        _write_synthetic_cspd_bundle(out_b, weights=w, model_cfg=disk_cfg, tok_fp=tok_fp, revision="d" * 40)
        rpath = out_dir / "receipt.json"
        rpath.write_text("{}\n", encoding="utf-8")
        return PipelineResult(run_dir=out_dir, verdict="improved", receipt_path=rpath, artifact_path=out_b, exit_code=0, receipt={})

    dollar_pipe = PipelineRecipe(
        model="Qwen/Qwen3-4B",
        steps=(
            StepSpec(id="p1", kind="cartridge", config={"dataset": "example:tiny-sft", "mode": "rl_expert", "steps": 4}),
            StepSpec(id="p2", kind="cartridge", config={"dataset": "example:tiny-sft", "mode": "rl_expert", "steps": 4}),
            StepSpec(
                id="cmp",
                kind="soft_prompt_compose",
                inputs={"e1": "$p1.cartridge_bundle", "e2": "$p2"},
                config={"min_remaining_context": 512},
            ),
        ),
    )
    dollar_res = run_pipeline_recipe(dollar_pipe, out_dir=tmp_path / "dollar_run", step_executor=_stub_dollar_exec)
    assert dollar_res.exit_code == 0 and dollar_res.artifact_path is not None
    assert load_cartridge_prefix(dollar_res.artifact_path).num_prefix_tokens == 64

    # 5. outside_calls() and CLI --no-eval --dry-run NEVER open unseen.jsonl!
    split_noeval = tmp_path / "cli_noeval_split"
    split_noeval.mkdir()
    (split_noeval / "train.jsonl").write_text('{"prompt":"Q1","completion":"ans_one"}\n', encoding="utf-8")
    (split_noeval / "unseen.jsonl").write_text("CORRUPT_UNSEEN_SHOULD_NOT_BE_READ\n", encoding="utf-8")
    (split_noeval / "split.json").write_text(
        json.dumps({"schema": SPLIT_SCHEMA, "shape": "prompt-completion", "train": [0], "unseen": [1]}),
        encoding="utf-8",
    )
    recipe_yaml = tmp_path / "cart_noeval.yaml"
    recipe_yaml.write_text(
        yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-4B",
                "transform": {
                    "kind": "cartridge",
                    "dataset": str(split_noeval / "train.jsonl"),
                    "cartridge": {"mode": "rl_expert"},
                },
                "budget": {"steps": 4},
                "eval": {"mode": "none"},
            }
        ),
        encoding="utf-8",
    )
    rec_obj = ApplianceRecipe.model_validate(yaml.safe_load(recipe_yaml.read_text(encoding="utf-8")))
    unseen_path = (split_noeval / "unseen.jsonl").resolve()
    orig_read_text = Path.read_text

    def _forbid_unseen_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.resolve() == unseen_path:
            raise AssertionError(f"unseen.jsonl must NEVER be opened under --no-eval: {self}")
        return orig_read_text(self, *args, **kwargs)

    with patch.object(Path, "read_text", _forbid_unseen_read):
        assert outside_calls(rec_obj, None) == []
        assert cli_main(["run", str(recipe_yaml), "--no-eval", "--dry-run"]) == 0


def test_w1b_r5_final_4_items(tmp_path: Path) -> None:
    """Verify connected-component certification, unmatched cache preservation,
    mutable revision ('main') rejection without matching weight digest, and config-anchored verification cache."""
    import gc
    from types import SimpleNamespace
    from unittest.mock import patch

    from actuator.adapters.specialist.cartridge import (
        _connected_split_group_keys,
        _reconcile_teacher_completions_cache,
        _verify_cartridge_contract,
        compute_base_model_arch_fingerprint,
        compute_base_model_fingerprint,
        compute_model_weights_digest,
        compute_tokenizer_fingerprint,
        evaluate_cartridge_ship_gate,
    )

    # 1. 8 copies of identical prompt under distinct split_keys collapse to 1 connected component in ship gate
    dup_report = [{"prompt": "What is 2+2?", "target": "4", "split_key": f"k{i}"} for i in range(8)]
    comp_keys = _connected_split_group_keys(dup_report)
    assert len(set(comp_keys)) == 1
    gate = evaluate_cartridge_ship_gate(
        [2.0] * 8,
        [1.0] * 8,
        group_keys=comp_keys,
        min_eval_items=6,
    )
    assert gate["certified"] is False
    assert gate["n_items"] == 1

    # 2. First pass never pops unmatched cached answers ([ans_one, missing] with cache [ans_two] -> [ans_one, ans_two])
    reconciled = _reconcile_teacher_completions_cache(
        [
            {"prompt": "Q1", "target": "ans_one", "split_key": "g1"},
            {"prompt": "Q1", "split_key": "g1"},
        ],
        [{"prompt": "Q1", "completion": "ans_two", "split_key": "g1"}],
        allow_missing_target=False,
    )
    assert [r["target"] for r in reconciled] == ["ans_one", "ans_two"]

    # 3. Mutable branch revisions ('main' == 'main') MUST NOT skip weight-content digest verification
    disk_cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "vocab_size": 1000,
        "tie_word_embeddings": True,
        "max_position_embeddings": 2048,
    }
    tok_fp = compute_tokenizer_fingerprint({"vocab_size": 1000, "eos_token_id": 1, "bos_token_id": 0})
    ckpt_dir = tmp_path / "mutable_main_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"ORIGINAL_MAIN_WEIGHTS_1111")
    digest_orig = compute_model_weights_digest(ckpt_dir)
    assert digest_orig is not None
    from actuator.adapters.specialist.cartridge import _resolve_writer_revision_and_digest

    # Both writers share _resolve_writer_revision_and_digest, which MUST emit the real digest for mutable 'main'
    # and skip hashing (returning None) when an immutable 40-hex commit SHA is present.
    w_rev, w_src, w_dig, _w_live = _resolve_writer_revision_and_digest(
        SimpleNamespace(config=SimpleNamespace(_commit_hash="main", _name_or_path=str(ckpt_dir))),
        {"_name_or_path": str(ckpt_dir), **disk_cfg},
        str(ckpt_dir),
    )
    assert w_rev == "main" and w_src is not None and w_dig == digest_orig
    sha_pin = "9" * 40
    w_rev_p, _w_src_p, w_dig_p, _w_live_p = _resolve_writer_revision_and_digest(
        SimpleNamespace(config=SimpleNamespace(_commit_hash=sha_pin, _name_or_path=str(ckpt_dir))),
        {"_name_or_path": str(ckpt_dir), **disk_cfg},
        str(ckpt_dir),
    )
    assert w_rev_p == sha_pin and w_dig_p is None
    # Combination: _commit_hash='main' with snapshots/<40-hex> path MUST preserve 'main' & compute digest to match reader!
    snap_dir = tmp_path / "hub" / "snapshots" / sha_pin
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
    (snap_dir / "model.safetensors").write_bytes(b"SNAP_MAIN_WEIGHTS_3333")
    snap_model = SimpleNamespace(
        config=SimpleNamespace(
            _commit_hash="main",
            _name_or_path=str(snap_dir),
            to_dict=lambda: dict(disk_cfg),
        )
    )
    s_rev, s_src, s_dig, _s_live = _resolve_writer_revision_and_digest(
        snap_model, {"_name_or_path": str(snap_dir), **disk_cfg}, str(snap_dir)
    )
    assert s_rev == "main" and s_dig == compute_model_weights_digest(snap_dir)
    _verify_cartridge_contract(
        {
            "mode": "rl_expert",
            "base_model": str(snap_dir),
            "base_model_revision": s_rev,
            "base_model_source_id": s_src,
            "tokenizer_fingerprint": tok_fp,
            "base_model_arch_fingerprint": compute_base_model_arch_fingerprint(disk_cfg),
            "base_model_fingerprint": compute_base_model_fingerprint(
                disk_cfg, tokenizer_fingerprint=tok_fp, base_model_revision=s_rev
            ),
            "base_model_weights_digest": s_dig,
            "hidden_size": 16,
        },
        model_or_config=snap_model,
    )
    main_cfg = {
        "mode": "rl_expert",
        "base_model": str(ckpt_dir),
        "base_model_revision": w_rev,
        "base_model_source_id": w_src,
        "tokenizer_fingerprint": tok_fp,
        "base_model_arch_fingerprint": compute_base_model_arch_fingerprint(disk_cfg),
        "base_model_fingerprint": compute_base_model_fingerprint(
            disk_cfg, tokenizer_fingerprint=tok_fp, base_model_revision=w_rev
        ),
        "base_model_weights_digest": w_dig,
        "hidden_size": 16,
    }
    _verify_cartridge_contract(
        main_cfg,
        model_or_config=SimpleNamespace(
            config=SimpleNamespace(
                _commit_hash="main",
                _name_or_path=str(ckpt_dir),
                to_dict=lambda: dict(disk_cfg),
            )
        ),
    )
    (ckpt_dir / "model.safetensors").write_bytes(b"REPLACED_MAIN_WEIGHTS_2222")
    with pytest.raises(ContractMismatch, match="weights digest mismatch"):
        _verify_cartridge_contract(
            main_cfg,
            model_or_config=SimpleNamespace(
                config=SimpleNamespace(
                    _commit_hash="main",
                    _name_or_path=str(ckpt_dir),
                    to_dict=lambda: dict(disk_cfg),
                )
            ),
        )

    # 4. Config object is anchored & identity-checked so recycled id(config) never skips verification
    sha_ok = "c" * 40
    sha_bad = "f" * 40
    bundle_dir, _ = _write_synthetic_cspd_bundle(
        tmp_path / "anchored_bundle",
        weights=np.ones((8, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        revision=sha_ok,
    )
    prefix = load_cartridge_prefix(bundle_dir)

    class _CfgObj:
        def __init__(self, rev: str) -> None:
            self._commit_hash = rev
            self._name_or_path = "Qwen/Qwen3-4B"

        def to_dict(self) -> dict[str, Any]:
            return dict(disk_cfg)

    class _ModelObj:
        def __init__(self, cfg: Any) -> None:
            self.config = cfg

    good_cfg = _CfgObj(sha_ok)
    model = _ModelObj(good_cfg)
    prefix.verify_against_model(model)
    assert prefix._is_verified_target(model) is True
    del good_cfg
    model.config = _CfgObj("e" * 40)
    gc.collect()
    bad_cfg = _CfgObj(sha_bad)
    model.config = bad_cfg
    assert prefix._is_verified_target(model) is False
    with pytest.raises(ContractMismatch, match="base_model_revision"):
        prefix.verify_against_model(model)

    # 5. Live GPU catch (transformers 5.26) + zero cache-advancement race:
    # Live models without config._commit_hash verify strictly against actual in-memory parameters
    # (compute_live_model_weights_digest), NEVER via post-hoc HF Hub cache lookups!
    from actuator.adapters.specialist.cartridge import compute_live_model_weights_digest
    from actuator.compress.soft_prompt import compose_soft_prompts

    class _LiveStubModel:
        def __init__(self, params: dict[str, np.ndarray], *, rev: str | None = None) -> None:
            self._params = params
            self.config = SimpleNamespace(
                _commit_hash=rev,
                _name_or_path="Qwen/Qwen3-4B",
                to_dict=lambda: dict(disk_cfg),
            )

        def named_parameters(self) -> list[tuple[str, np.ndarray]]:
            return list(self._params.items())

    params_a = {"embed.weight": np.ones((8, 16), dtype=np.float32)}
    params_b = {"embed.weight": np.full((8, 16), 2.0, dtype=np.float32)}
    model_a = _LiveStubModel(params_a, rev=None)
    model_b = _LiveStubModel(params_b, rev=None)
    h_rev_b, h_src_b, h_dig_b, h_live_b = _resolve_writer_revision_and_digest(
        model_b, {"_name_or_path": "Qwen/Qwen3-4B", **disk_cfg}, "Qwen/Qwen3-4B"
    )
    assert h_rev_b is None and h_src_b == "Qwen/Qwen3-4B" and h_dig_b is None
    assert h_live_b == compute_live_model_weights_digest(model_b)
    assert h_live_b != compute_live_model_weights_digest(model_a)

    # Compose two bundles trained on checkpoint B (even with rev=None or pinned 40-hex commit):
    hub_sha_b = "7" * 40
    hub_b1, _ = _write_synthetic_cspd_bundle(
        tmp_path / "hub_b1",
        weights=np.ones((8, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model="Qwen/Qwen3-4B",
        revision=hub_sha_b,
        live_weights_digest=h_live_b,
    )
    hub_b2, _ = _write_synthetic_cspd_bundle(
        tmp_path / "hub_b2",
        weights=np.full((8, 16), 2.0, dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model="Qwen/Qwen3-4B",
        revision=hub_sha_b,
        live_weights_digest=h_live_b,
    )
    comp_out = tmp_path / "hub_composed"
    compose_soft_prompts([hub_b1, hub_b2], comp_out)

    # Loading B's composed bundle onto live model_b (no _commit_hash, transformers 5.26) SUCCEEDS via live parameter hash!
    loaded_b = load_cartridge_prefix(comp_out, model=model_b)
    assert loaded_b.num_prefix_tokens == 16
    assert loaded_b._is_verified_target(model_b) is True

    # Loading B's composed bundle onto still-loaded checkpoint A (same _name_or_path="Qwen/Qwen3-4B",
    # even if cache refs/main advanced to B!) MUST FAIL CLOSED on live weight mismatch!
    with pytest.raises(ContractMismatch, match="live model weights digest mismatch"):
        load_cartridge_prefix(comp_out, model=model_a)

    # Pinned model_b carrying matching 40-hex _commit_hash skips live parameter hashing completely!
    model_b_pinned = _LiveStubModel(params_b, rev=hub_sha_b)
    with patch(
        "actuator.adapters.specialist.cartridge.compute_live_model_weights_digest",
        side_effect=AssertionError("must not hash live params when immutable 40-hex SHAs match"),
    ):
        loaded_pinned = load_cartridge_prefix(comp_out, model=model_b_pinned)
        assert loaded_pinned.num_prefix_tokens == 16

    # Unpinned composition of two bundles from A vs B MUST fail closed on live_weights_digest mismatch!
    unp_a, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unp_a",
        weights=np.ones((8, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model="Qwen/Qwen3-4B",
        revision=None,
        live_weights_digest=compute_live_model_weights_digest(model_a),
    )
    unp_b, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unp_b",
        weights=np.full((8, 16), 2.0, dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model="Qwen/Qwen3-4B",
        revision=None,
        live_weights_digest=h_live_b,
    )
    with pytest.raises(ContractMismatch, match="base_model_live_weights_digest"):
        compose_soft_prompts([unp_a, unp_b], tmp_path / "unp_bad_comp")

    # 6. Order-independent contradictory live digest detection even when bundle[0] is disk-only,
    # AND compatible cross-dtype (FP32 vs BF16) composition when immutable 40-hex commit SHAs match!
    unp_disk_only, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unp_disk_only",
        weights=np.ones((8, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model=str(ckpt_dir),
        revision=None,
        weights_digest=digest_orig,
        live_weights_digest=None,
    )
    unp_disk_live_a, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unp_disk_live_a",
        weights=np.full((8, 16), 2.0, dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model=str(ckpt_dir),
        revision=None,
        weights_digest=digest_orig,
        live_weights_digest=compute_live_model_weights_digest(model_a),
    )
    unp_disk_live_b, _ = _write_synthetic_cspd_bundle(
        tmp_path / "unp_disk_live_b",
        weights=np.full((8, 16), 3.0, dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model=str(ckpt_dir),
        revision=None,
        weights_digest=digest_orig,
        live_weights_digest=h_live_b,
    )
    for perm in (
        [unp_disk_only, unp_disk_live_a, unp_disk_live_b],
        [unp_disk_live_a, unp_disk_only, unp_disk_live_b],
    ):
        with pytest.raises(ContractMismatch, match="base_model_live_weights_digest"):
            compose_soft_prompts(perm, tmp_path / f"unp_order_bad_{len(perm)}_{perm[0].name}")

    # Equal immutable 40-hex commit SHAs allow composing BF16 + FP32 runs (omitting live digest on output):
    pinned_bf16, _ = _write_synthetic_cspd_bundle(
        tmp_path / "pinned_bf16",
        weights=np.ones((8, 16), dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model="Qwen/Qwen3-4B",
        revision=hub_sha_b,
        live_weights_digest="1" * 64,
    )
    pinned_fp32, _ = _write_synthetic_cspd_bundle(
        tmp_path / "pinned_fp32",
        weights=np.full((8, 16), 2.0, dtype=np.float32),
        model_cfg=disk_cfg,
        tok_fp=tok_fp,
        base_model="Qwen/Qwen3-4B",
        revision=hub_sha_b,
        live_weights_digest="2" * 64,
    )
    cross_dtype_out = tmp_path / "pinned_cross_dtype_out"
    compose_soft_prompts([pinned_bf16, pinned_fp32], cross_dtype_out)
    cross_cfg = json.loads((cross_dtype_out / CARTRIDGE_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert cross_cfg["base_model_revision"] == hub_sha_b
    assert "base_model_live_weights_digest" not in cross_cfg
