"""Real billing, budget preservation, checkpoint integrity, and Modal volume persistence invariants."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

from actuator.audit import spend
from actuator.errors import ActuatorRefusal
from actuator.io import checkpoints as ckpt
from actuator.probes.group_judge import GroupJudge
from actuator.probes.judge import LLMJudge
from actuator.server.api import _extract_pipeline_doc

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_valid_safetensors(path: Path) -> None:
    payload = b"\x00\x00\x80\x3f" * 4
    header = json.dumps(
        {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(payload)]}}
    ).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload)


def _write_valid_zip_archive(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02N.")


def _load_modal_path_helpers() -> tuple[Any, Any]:
    modal_path = REPO_ROOT / "deploy" / "modal_actuator.py"
    if importlib.util.find_spec("modal") is not None:
        spec = importlib.util.spec_from_file_location("_modal_actuator_real", modal_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.resolve_run_dir, mod._parse_extra_args

    tree = ast.parse(modal_path.read_text(encoding="utf-8"), filename=str(modal_path))
    wanted = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "WORKSPACE_DIR" for t in node.targets)
        )
        or (
            isinstance(node, ast.FunctionDef)
            and node.name in {"resolve_run_dir", "_parse_extra_args"}
        )
    ]
    ns: dict[str, Any] = {"Path": Path, "shlex": shlex, "sys": sys, "time": time}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(modal_path), "exec"), ns)
    return ns["resolve_run_dir"], ns["_parse_extra_args"]


def test_spend_ledger_hard_cap_and_unknown_price_fail_closed(tmp_path: Path) -> None:
    def call(meter: spend.SpendLedger, model: str, inp: int, out: int) -> float:
        held = meter.reserve(model, max_input_tokens=inp, max_output_tokens=out)
        return meter.settle(held, actual_input_tokens=inp, actual_output_tokens=out)

    ledger = spend.SpendLedger(max_cost_usd=1.00)
    assert math.isclose(
        call(ledger, "gpt-4o", 100_000, 50_000),
        0.75,
        rel_tol=1e-6,
    )
    assert not ledger.stopped_budget

    with pytest.raises(spend.SpendLimitExceededError) as cap_exc:
        call(ledger, "gpt-4o", 100_000, 50_000)
    assert cap_exc.value.code == "spend_limit_exceeded" and ledger.stopped_budget is True
    snap = ledger.snapshot()
    assert snap["calls"] == 1 and math.isclose(snap["total_usd"], 0.75, rel_tol=1e-6)

    unk = spend.SpendLedger(max_cost_usd=5.00)
    with pytest.raises(spend.UnknownPriceError) as unk_exc:
        call(unk, "unknown-proprietary-model-x", 1000, 100)
    assert unk_exc.value.code == "unknown_price" and unk.snapshot()["calls"] == 0
    with pytest.raises(spend.UnknownPriceError):
        unk.record_gpu_seconds(120.0)

    priced = spend.SpendLedger(
        max_cost_usd=5.00,
        price_table={"unknown-proprietary-model-x": spend.ModelPrice(1.0, 2.0)},
        gpu_hourly_usd=3.60,
    )
    assert math.isclose(
        call(priced, "unknown-proprietary-model-x", 500_000, 250_000),
        1.0,
        rel_tol=1e-6,
    )
    assert math.isclose(priced.record_gpu_seconds(1800.0), 1.8, rel_tol=1e-6)
    loaded = json.loads(priced.write_json(tmp_path / "spend.json").read_text(encoding="utf-8"))
    assert loaded["schema"] == "actuator.spend/v1" and math.isclose(
        loaded["total_usd"], 2.8, rel_tol=1e-5
    )

    fired = 0

    def _counting_transport(url: str, payload: Any, headers: Any, timeout: float) -> dict[str, Any]:
        nonlocal fired
        fired += 1
        return {
            "choices": [{"message": {"content": '{"score": 0.9}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    tiny = spend.SpendLedger(max_cost_usd=0.000001)
    with pytest.raises(spend.SpendLimitExceededError):
        LLMJudge.from_spec(
            "judge:gpt-4o?max_tokens=256", transport=_counting_transport, spend_ledger=tiny
        ).grade_batch_sync(["p"], ["c"])
    with pytest.raises(spend.UnknownPriceError):
        GroupJudge.from_spec(
            "judge:group:unlisted-paid-model?permutations=2",
            transport=_counting_transport,
            spend_ledger=unk,
        ).grade_groups([("p", ["a", "b"], None, None)])
    assert fired == 0

    with spend.use_spend_ledger(tiny):
        assert spend.active_spend_ledger() is tiny
    assert spend.active_spend_ledger() is None


def test_spend_ledger_thread_and_cross_process_flock_cap(tmp_path: Path) -> None:
    ledger = spend.SpendLedger(
        max_cost_usd=1.00, price_table={"paid-m": spend.ModelPrice(1.0, 1.0)}
    )
    successes = 0
    refusals = 0
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def _worker() -> None:
        nonlocal successes, refusals
        barrier.wait()
        try:
            res = ledger.reserve("paid-m", max_input_tokens=200_000, max_output_tokens=200_000)
            with lock:
                successes += 1
            ledger.settle(res, actual_input_tokens=200_000, actual_output_tokens=200_000)
        except spend.SpendLimitExceededError:
            with lock:
                refusals += 1

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert successes == 2 and refusals == 4
    assert ledger.total_usd <= 1.00 + 1e-9 and ledger.stopped_budget is True

    ledger_file = tmp_path / "shared-spend.json"
    parent = spend.SpendLedger.from_env_or_create(
        max_cost_usd=1.00, gpu_hourly_usd=3.60, ledger_path=ledger_file
    )
    worker_py = tmp_path / "spend_child.py"
    worker_py.write_text(
        "import sys\n"
        "from actuator.audit.spend import SpendLimitExceededError, active_spend_ledger\n"
        "led = active_spend_ledger()\n"
        "assert led is not None\n"
        "try:\n"
        "    led.record_gpu_seconds(400.0)\n"
        "    sys.exit(0)\n"
        "except SpendLimitExceededError:\n"
        "    sys.exit(42)\n",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        spend.SPEND_LEDGER_PATH_ENV: str(ledger_file),
    }
    codes = [
        p.wait(timeout=30)
        for p in [subprocess.Popen([sys.executable, str(worker_py)], env=env) for _ in range(5)]
    ]
    assert codes.count(0) == 2 and codes.count(42) == 3
    assert parent.total_usd == pytest.approx(0.80, rel=1e-4) and parent.total_usd <= 1.00 + 1e-9


def test_studio_extract_pipeline_doc_preserves_budget_max_cost_usd() -> None:
    raw = {
        "model": "Qwen/Qwen3-0.6B",
        "run": {"id": "cap-run", "seed": 42},
        "budget": {"max_cost_usd": 2.50, "steps": 50},
        "report": "runs/cap-run/",
        "deliver": "train_step",
        "steps": [
            {
                "id": "train_step",
                "kind": "sft",
                "inputs": {"data": "example:tiny-sft"},
                "config": {"steps": 10},
            }
        ],
    }
    extracted = _extract_pipeline_doc(raw)
    assert extracted["budget"] == {"max_cost_usd": 2.50, "steps": 50}
    assert extracted["run"] == {"id": "cap-run", "seed": 42}
    assert extracted["report"] == "runs/cap-run/" and extracted["deliver"] == "train_step"
    extracted["budget"]["max_cost_usd"] = 999.0
    assert raw["budget"]["max_cost_usd"] == 2.50


def test_checkpoints_reject_weightless_torn_fsdp_and_truncated_archives(tmp_path: Path) -> None:
    def _mk_ckpt(name: str, step: int, *, with_config: bool = True) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
        if with_config:
            (d / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
        return d

    good = _mk_ckpt("checkpoint-10", 10)
    _write_valid_safetensors(good / "model.safetensors")
    _write_valid_zip_archive(good / "optimizer.pt")
    assert ckpt.checkpoint_problem(good) is None
    ckpt.refuse_unresumable(good)

    weightless = _mk_ckpt("checkpoint-weightless", 5)
    assert ckpt.checkpoint_problem(weightless) is not None
    with pytest.raises(ActuatorRefusal):
        ckpt.refuse_unresumable(weightless)

    fsdp = _mk_ckpt("checkpoint-fsdp", 8, with_config=False)
    _write_valid_zip_archive(fsdp / "pytorch_model_fsdp_rank0.bin")
    (fsdp / "optimizer_0_rank0.bin").write_bytes(b"PK\x03\x04truncated-fsdp-optimizer")
    assert ckpt.is_fsdp_checkpoint(fsdp) is True and ckpt.checkpoint_problem(fsdp) is not None
    with pytest.raises(ActuatorRefusal):
        ckpt.refuse_unresumable(fsdp)

    trunc_zip = _mk_ckpt("checkpoint-trunc-zip", 12)
    _write_valid_safetensors(trunc_zip / "model.safetensors")
    (trunc_zip / "optimizer.pt").write_bytes(b"PK\x03\x04" + b"\x00" * 32)
    assert ckpt.is_torch_archive_whole(trunc_zip / "optimizer.pt") is False
    assert ckpt.checkpoint_problem(trunc_zip) is not None
    with pytest.raises(ActuatorRefusal):
        ckpt.refuse_unresumable(trunc_zip)

    bad_st = tmp_path / "broken.safetensors"
    bad_st.write_bytes((100).to_bytes(8, "little") + b'{"w":{"dtype":"F32"}}')
    assert ckpt.safetensors_tensors(bad_st) is None


def test_modal_actuator_rejects_out_outside_workspace() -> None:
    resolve_run_dir, parse_extra_args = _load_modal_path_helpers()

    for bad_out in ("/tmp/lost-run", "/workspace", "/workspace/../etc/escape", "../../escape"):
        with pytest.raises(SystemExit) as exit_exc:
            resolve_run_dir(bad_out, "Qwen/Qwen3-4B")
        assert exit_exc.value.code == 2

    for bad_extra in ("--steps 10 --out /tmp/sneaky", "--out=/tmp/sneaky"):
        with pytest.raises(SystemExit) as extra_exc:
            parse_extra_args(bad_extra)
        assert extra_exc.value.code == 2

    ws = Path("/workspace").resolve()
    assert resolve_run_dir("my-run", "Qwen/Qwen3-4B").is_relative_to(ws)
    assert resolve_run_dir("/workspace/runs/my-run", "Qwen/Qwen3-4B").is_relative_to(ws)
    assert parse_extra_args("--steps 20 --eval fast") == ["--steps", "20", "--eval", "fast"]
