"""Regression guards for pipeline CLI, compatibility, resume, integrity, MLX, GGUF, and calibration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.actuators import _calibration, _mlx_compress, dynamic_gguf, quantize
from actuator.audit.evidence import write_with_digest
from actuator.cli import _main as cli_main
from actuator.errors import ActuatorRefusal
from actuator.recipes import compat, sequence
from actuator.recipes.hardware import Machine


def _make_stub_model(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}),
        encoding="utf-8",
    )
    return path


def test_run_pipeline_overwrite_validates_before_deleting_out(tmp_path: Path) -> None:
    model = _make_stub_model(tmp_path / "model")
    out_dir = tmp_path / "existing-out"
    out_dir.mkdir()
    sentinel = out_dir / "important.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    # Invalid stage ordering (rotate after quantized export) must refuse BEFORE deleting --out.
    bad_pipeline = tmp_path / "bad-pipeline.yaml"
    bad_pipeline.write_text(
        "name: bad\n"
        f"model: {model}\n"
        "stages:\n"
        "  - kind: export\n"
        "    runtime: gguf\n"
        "    quant: q4_k_m\n"
        "  - kind: rotate\n",
        encoding="utf-8",
    )
    code = cli_main.main(["run", str(bad_pipeline), "--out", str(out_dir), "--overwrite"])
    assert code == cli_main.EXIT_REFUSED
    assert sentinel.read_text(encoding="utf-8") == "keep-me"


def test_overwrite_refuses_input_overlap_cli_and_sdk(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    model = _make_stub_model(root / "model")
    sentinel = model / "weights.txt"
    sentinel.write_text("precious-weights", encoding="utf-8")
    cal = root / "cal.jsonl"
    cal.write_text('{"text": "hello"}\n', encoding="utf-8")

    pipeline_file = root / "pipe.yaml"
    pipeline_file.write_text(
        "name: overlap\n"
        f"model: {model}\n"
        f"calibration_data: {cal}\n"
        "stages:\n"
        "  - kind: export\n"
        "    runtime: gguf\n"
        "    quant: q4_k_m\n",
        encoding="utf-8",
    )

    # CLI: --out is ancestor of model/recipe/data -> must refuse BEFORE deleting anything.
    code = cli_main.main(["run", str(pipeline_file), "--out", str(root), "--overwrite"])
    assert code == cli_main.EXIT_REFUSED
    assert sentinel.read_text(encoding="utf-8") == "precious-weights"
    assert pipeline_file.is_file()

    # SDK: --out equals model dir with overwrite=True -> must refuse BEFORE deleting anything.
    with pytest.raises(ActuatorRefusal):
        sequence.run_pipeline_recipe(
            pipeline_file,
            out=model,
            overwrite=True,
            executors={"export": lambda st, ctx, d: d / "model.gguf"},
        )
    assert sentinel.read_text(encoding="utf-8") == "precious-weights"

    # SDK: fresh run into non-empty --out without overwrite=True must refuse.
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ActuatorRefusal):
        sequence.run_pipeline_recipe(
            pipeline_file,
            out=nonempty,
            overwrite=False,
            executors={"export": lambda st, ctx, d: d / "model.gguf"},
        )
    assert (nonempty / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_resume_relative_artifact_paths_and_inherited_data_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    model = _make_stub_model(tmp_path / "model")
    cal = tmp_path / "cal.jsonl"
    cal.write_text('{"text": "sample 1"}\n', encoding="utf-8")
    ev = tmp_path / "eval.jsonl"
    ev.write_text('{"text": "eval 1"}\n', encoding="utf-8")

    recipe = sequence.load_pipeline_recipe(
        {
            "name": "rel-resume",
            "model": str(model),
            "calibration_data": str(cal),
            "eval_data": str(ev),
            "stages": [
                {"kind": "export", "runtime": "gguf", "quant": "q4_k_m"},
                {"kind": "eval", "eval": "quantized", "runtime": "gguf"},
            ],
        }
    )

    calls: list[str] = []
    seen_eval_input: list[str] = []

    def fake_export(stage: Any, ctx: sequence.PipelineContext, stage_dir: Path) -> sequence.StageResult:
        calls.append("export")
        gguf_file = stage_dir / "gguf" / "model.gguf"
        gguf_file.parent.mkdir(parents=True, exist_ok=True)
        gguf_file.write_bytes(b"GGUF\x03\x00\x00\x00")
        # Return cwd-relative path (relative --out) to exercise path canonicalization on resume.
        return sequence.StageResult(artifact=str(gguf_file), artifact_kind="gguf")

    def fail_eval(stage: Any, ctx: sequence.PipelineContext, stage_dir: Path) -> sequence.StageResult:
        calls.append("eval-fail")
        raise RuntimeError("simulated interruption")

    def ok_eval(stage: Any, ctx: sequence.PipelineContext, stage_dir: Path) -> sequence.StageResult:
        calls.append("eval-ok")
        seen_eval_input.append(ctx.current_artifact)
        q_doc = {"runtime": "gguf", "files": [{"file": "model.gguf", "kld_mean": 0.01}]}
        write_with_digest(
            stage_dir / "quantized.json",
            (json.dumps(q_doc, indent=2) + "\n").encode("utf-8"),
        )
        return sequence.StageResult(
            artifact=str(stage_dir),
            artifact_kind=ctx.current_kind,
            metadata={"quantized_file": str(stage_dir / "quantized.json")},
        )

    rel_out = Path("runs/rel-pipe")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        sequence.run_pipeline_recipe(
            recipe,
            out=rel_out,
            executors={"export": fake_export, "eval": fail_eval},
        )
    assert calls == ["export", "eval-fail"]

    # Resume with unchanged data: stage 1 is reused and stage 2 receives the exact existing file path.
    resumed = sequence.run_pipeline_recipe(
        recipe,
        out=rel_out,
        resume=True,
        executors={"export": fake_export, "eval": ok_eval},
    )
    assert resumed["resumed_stages"] == ["01-export"]
    assert calls == ["export", "eval-fail", "eval-ok"]
    assert Path(seen_eval_input[0]).is_file()
    assert Path(seen_eval_input[0]).resolve() == (tmp_path / "runs/rel-pipe/01-export/gguf/model.gguf").resolve()

    # Mutate inherited calibration data -> resume into a new dir must invalidate 01-export.
    cal.write_text('{"text": "sample 1 MODIFIED"}\n', encoding="utf-8")
    resumed_after_edit = sequence.run_pipeline_recipe(
        recipe,
        out=Path("runs/rel-pipe-2"),
        resume=True,
        resume_from=rel_out,
        executors={"export": fake_export, "eval": ok_eval},
    )
    assert resumed_after_edit["resumed_stages"] == []
    assert calls.count("export") == 2


def test_recover_and_draft_head_ordering_preflight(tmp_path: Path) -> None:
    model = _make_stub_model(tmp_path / "model")
    linux_cuda = Machine("cuda", (24.0,), ("GPU-0",), (24.0,), ((8, 6),))

    # 1. Valid ordered pipeline: vLLM export -> EoRA recovery is now live and ordered.
    valid_recipe = sequence.load_pipeline_recipe(
        {
            "name": "vllm-recover-valid",
            "model": str(model),
            "stages": [
                {"kind": "export", "runtime": "vllm", "scheme": "W4A16"},
                {"kind": "recover", "method": "eora"},
            ],
        }
    )
    valid_report = compat.validate_sequence(
        valid_recipe,
        machine=linux_cuda,
        host_os="linux",
        host_arch="x86_64",
    )
    assert valid_report.ok
    assert valid_report.state == "ordered"

    # 2. Invalid artifact handoff: EoRA recovery on a GGUF export is refused preflight.
    gguf_recover_recipe = sequence.load_pipeline_recipe(
        {
            "name": "gguf-recover-blocked",
            "model": str(model),
            "stages": [
                {"kind": "export", "runtime": "gguf", "quant": "q4_k_m"},
                {"kind": "recover", "method": "eora"},
            ],
        }
    )
    gguf_report = compat.validate_sequence(
        gguf_recover_recipe,
        machine=linux_cuda,
        host_os="linux",
        host_arch="x86_64",
    )
    assert not gguf_report.ok
    assert any(i.code == "artifact_kind_mismatch" for i in gguf_report.issues)

    # 3. Invalid ordering: weight mutation (`rotate`) after `draft_head` is refused preflight,
    #    and stage 1 never executes.
    bad_order_recipe = sequence.load_pipeline_recipe(
        {
            "name": "draft-before-rotate-blocked",
            "model": str(model),
            "stages": [
                {"kind": "draft_head", "method": "eagle3"},
                {"kind": "rotate"},
            ],
        }
    )
    order_report = compat.validate_sequence(
        bad_order_recipe,
        machine=linux_cuda,
        host_os="linux",
        host_arch="x86_64",
    )
    assert not order_report.ok
    assert any(i.code == "mutation_after_draft_head" for i in order_report.issues)

    stage1_ran = False

    def spy_export(stage: Any, ctx: sequence.PipelineContext, stage_dir: Path) -> sequence.StageResult:
        nonlocal stage1_ran
        stage1_ran = True
        return sequence.StageResult(artifact=str(stage_dir / "model.gguf"), artifact_kind="gguf")

    with pytest.raises(ActuatorRefusal):
        sequence.run_pipeline_recipe(
            gguf_recover_recipe,
            out=tmp_path / "out-blocked",
            executors={"export": spy_export},
            machine=linux_cuda,
            host_os="linux",
            host_arch="x86_64",
        )
    assert not stage1_ran


def test_pipeline_explain_detects_tampered_quantized_json(tmp_path: Path) -> None:
    model = _make_stub_model(tmp_path / "model")
    ev = tmp_path / "eval.jsonl"
    ev.write_text('{"text": "eval"}\n', encoding="utf-8")
    recipe = sequence.load_pipeline_recipe(
        {
            "name": "tamper-test",
            "model": str(model),
            "eval_data": str(ev),
            "stages": [
                {"kind": "export", "runtime": "gguf", "quant": "q4_k_m"},
                {"kind": "eval", "eval": "quantized", "runtime": "gguf"},
            ],
        }
    )

    def fake_export(stage: Any, ctx: sequence.PipelineContext, stage_dir: Path) -> sequence.StageResult:
        f = stage_dir / "gguf" / "model.gguf"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"GGUF\x03\x00\x00\x00")
        return sequence.StageResult(artifact=str(f), artifact_kind="gguf")

    def fake_eval(stage: Any, ctx: sequence.PipelineContext, stage_dir: Path) -> sequence.StageResult:
        q_doc = {
            "runtime": "gguf",
            "files": [{"file": "model.gguf", "kld_mean": 0.02, "sanity": {"passed": True}}],
        }
        write_with_digest(
            stage_dir / "quantized.json",
            (json.dumps(q_doc, indent=2) + "\n").encode("utf-8"),
        )
        return sequence.StageResult(
            artifact=str(stage_dir),
            artifact_kind=ctx.current_kind,
            metadata={"quantized_file": str(stage_dir / "quantized.json")},
        )

    out_dir = tmp_path / "run-ok"
    sequence.run_pipeline_recipe(
        recipe,
        out=out_dir,
        executors={"export": fake_export, "eval": fake_eval},
    )

    # Intact receipt verifies cleanly.
    assert cli_main.main(["explain", str(out_dir)]) == cli_main.EXIT_OK

    # Tamper with quantized.json -> explain must report integrity failure and exit non-zero.
    q_path = out_dir / "02-eval" / "quantized.json"
    tampered = json.loads(q_path.read_text(encoding="utf-8"))
    tampered["files"][0]["kld_mean"] = 0.0001
    q_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")

    doc = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
    problems = cli_main.verify_pipeline_receipt(out_dir, doc)
    assert any("quantized.json" in p for p in problems)
    assert cli_main.main(["explain", str(out_dir)]) == cli_main.EXIT_REFUSED


def test_pipeline_cli_refuses_unsupported_single_stage_flags(tmp_path: Path) -> None:
    model = _make_stub_model(tmp_path / "model")
    pipe = tmp_path / "pipe.yaml"
    pipe.write_text(
        f"name: flags\nmodel: {model}\nstages:\n  - kind: export\n    runtime: gguf\n    quant: q4_k_m\n",
        encoding="utf-8",
    )
    assert cli_main.main(["run", str(pipe), "--dry-run", "--verify-export"]) == cli_main.EXIT_REFUSED
    assert cli_main.main(["run", str(pipe), "--dry-run", "--gpus", "2"]) == cli_main.EXIT_REFUSED


def test_mlx_dwq_cached_prequantizes_student_and_dynamic_quant_bpw_guards(tmp_path: Path) -> None:
    model = _make_stub_model(tmp_path / "model")

    # Unattainable target_bpw below affine 2-bit + scale/bias overhead (2.5 at g=64) refuses.
    with pytest.raises(ActuatorRefusal) as exc_low:
        _mlx_compress.validate_mlx_options(model, method="dynamic-quant", target_bpw=2.1)
    assert exc_low.value.code == "budget_infeasible"

    # Explicit q_bits conflicting with target_bpw refuses instead of silently replacing.
    with pytest.raises(ActuatorRefusal) as exc_conflict:
        _mlx_compress.validate_mlx_options(model, method="dynamic-quant", q_bits=5, target_bpw=4.5)
    assert exc_conflict.value.code == "compat_conflict"

    # Cached DWQ without quant_predicate must still pre-convert student and pass --quantized-model.
    commands: list[list[str]] = []

    def fake_runner(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        commands.append(list(cmd))
        return SimpleNamespace(returncode=0)

    _mlx_compress.run_mlx_compress(
        model,
        tmp_path / "mlx-out",
        method="dwq",
        q_bits=4,
        dwq_cache_targets=True,
        runner=fake_runner,
    )
    assert len(commands) == 3
    assert "convert" in commands[0]
    assert "--targets-only" in commands[1]
    assert "--target-dir" in commands[2]
    assert "--quantized-model" in commands[2]


def test_unknown_compute_cap_degraded_for_hw_sensitive_formats(tmp_path: Path) -> None:
    model = _make_stub_model(tmp_path / "model")
    traits = compat.inspect_model_traits(model, allow_hub=False)
    mixed_unknown = Machine("cuda", (24.0, 24.0), ("GPU-0", "GPU-1"), (24.0, 24.0), ((12, 0), None))
    assert mixed_unknown.has_unknown_compute_cap is True
    assert mixed_unknown.min_compute_cap_sm is None

    rep_tao = compat.validate_block(
        "export-torchao",
        traits,
        options={"scheme": "nvfp4"},
        machine=mixed_unknown,
        host_os="linux",
        host_arch="x86_64",
    )
    assert rep_tao.state == "degraded"
    assert any(i.code == "sm_unknown" for i in rep_tao.issues)

    rep_vllm = compat.validate_block(
        "export-vllm",
        traits,
        options={"scheme": "FP8_DYNAMIC"},
        machine=mixed_unknown,
        host_os="linux",
        host_arch="x86_64",
    )
    assert rep_vllm.state == "degraded"
    assert any(i.code == "sm_unknown" for i in rep_vllm.issues)


def test_gguf_tool_needs_masked_f16_and_calibration_budget_and_ram_fit() -> None:
    # Assistant-masked on f16 requires llama-quantize (not direct) and not llama-imatrix.
    direct, need_q, need_im = quantize._gguf_tool_needs(
        ["f16"], dynamic=False, imatrix=False, masked_imatrix=True
    )
    assert direct is False
    assert need_q is True
    assert need_im is False

    # Single turn-level character budget including marker across multipart tool output.
    row = {
        "messages": [
            {"role": "user", "content": "check"},
            {
                "role": "tool",
                "content": [
                    {"type": "text", "text": "A" * 300},
                    {"type": "text", "text": "B" * 300},
                ],
            },
            {"role": "assistant", "content": "done"},
        ]
    }
    compacted, count, removed = _calibration.compact_row_for_assistant_dense(
        row, "messages", tool_max_chars=120
    )
    assert count == 1
    assert removed > 0
    tool_parts = compacted["messages"][1]["content"]
    total_chars = sum(len(p["text"]) for p in tool_parts if isinstance(p, dict) and "text" in p)
    assert total_chars <= 120

    # summarize_tier_allocation refuses when offloaded MoE experts exceed RAM budget.
    meta = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 2,
        "qwen3moe.attention.head_count": 8,
        "qwen3moe.attention.head_count_kv": 2,
        "qwen3moe.embedding_length": 1024,
    }
    tensors = [
        dynamic_gguf.TensorInfo("blk.0.ffn_gate_exps.weight", (1024, 4096, 16), "f16", 1024 * 4096 * 16, 1024 * 4096 * 16 * 2),
        dynamic_gguf.TensorInfo("blk.1.ffn_gate_exps.weight", (1024, 4096, 16), "f16", 1024 * 4096 * 16, 1024 * 4096 * 16 * 2),
    ]
    with pytest.raises(ActuatorRefusal) as exc_ram:
        dynamic_gguf.summarize_tier_allocation(
            meta,
            tensors,
            tier_name="dynamic_q4",
            base_type="q4_k_m",
            tensor_overrides={},
            target_vram=None,
            cpu_moe=2,
            system_ram_bytes=2 * 1024**3,  # reserve floors available RAM to 0 -> offload cannot fit
            actual_total_bytes=4 * 1024**3,
        )
    assert exc_ram.value.code == "budget_infeasible"


def test_eval_stage_longctx_fields_and_pipeline_explain_verdicts(tmp_path: Path) -> None:
    """EvalStage accepts needles_per_length/max_agent_tasks and explain surfaces long-context/agent verdicts."""
    from actuator.cli._main import comparison_line, pipeline_verdicts
    from actuator.recipes.sequence import EvalStage

    stage = EvalStage(
        eval="quantized,long-context,agent-env",
        runtime="mlx",
        long_context_lengths=[2048, 4096],
        needles_per_length=2,
        agent_envs=["json-schema"],
        max_agent_tasks=4,
    )
    assert stage.needles_per_length == 2
    assert stage.max_agent_tasks == 4

    run_dir = tmp_path / "pipe_run"
    eval_dir = run_dir / "02-eval"
    eval_dir.mkdir(parents=True)
    # Standalone long-context + agent-env eval (files=[]) still yields a pipeline verdict item.
    doc = {
        "schema": "actuator.quantized/v1",
        "runtime": "mlx",
        "files": [],
        "long_context_recall": {
            "runtime": "mlx",
            "kv_quant": None,
            "lengths": [
                {"context": 2048, "passed": 2, "total": 2, "reference_passed": 2},
                {"context": 4096, "passed": 2, "total": 2, "reference_passed": 2},
            ],
            "overall_passed": 4,
            "overall_total": 4,
            "reference_overall_passed": 4,
        },
        "agent_verdict": {
            "runtime": "mlx",
            "envs": {
                "json-schema": {
                    "quant_passed": 3,
                    "ref_passed": 4,
                    "total": 4,
                    "p_one_sided": 0.04,
                }
            },
            "overall": {"quant_passed": 3, "ref_passed": 4, "total": 4, "p_one_sided": 0.04},
        },
    }
    (eval_dir / "quantized.json").write_text(json.dumps(doc), encoding="utf-8")
    verdicts = pipeline_verdicts(run_dir, [{"stage_id": "02-eval", "kind": "eval"}])
    assert len(verdicts) == 1
    assert verdicts[0]["long_context_recall"]["passed"] == 4
    assert verdicts[0]["long_context_recall"]["max_length"] == 4096
    assert verdicts[0]["agent_verdict"]["regressed_envs"] == ["json-schema"]
    line = comparison_line(verdicts[0])
    assert "long-context recall 4/4 (up to 4,096 tokens)" in line
    assert "agent verdict 3/4 (ref 4/4) [regressed: json-schema]" in line

    # Multi-file quantized.json attaches top-level long-context/agent verdicts only to file 0,
    # and p_one_sided=None falls back cleanly to p_value without TypeError.
    multi_dir = tmp_path / "multi_run" / "02-eval"
    multi_dir.mkdir(parents=True)
    multi_doc = {
        "schema": "actuator.quantized/v1",
        "runtime": "gguf",
        "files": [
            {"file": "model-q4_k_m.gguf", "kld_mean": 0.02},
            {"file": "model-q8_0.gguf", "kld_mean": 0.001},
        ],
        "long_context_recall": {
            "lengths": [{"context": 2048, "passed": 2, "total": 2}],
            "overall_passed": 2,
            "overall_total": 2,
        },
        "agent_verdict": {
            "tool_call_json": {
                "schema_adherence": {
                    "quant_passed": 2,
                    "ref_passed": 4,
                    "total": 4,
                    "p_one_sided": None,
                    "p_value": 0.03,
                }
            },
            "envs": {},
        },
    }
    (multi_dir / "quantized.json").write_text(json.dumps(multi_doc), encoding="utf-8")
    multi_verdicts = pipeline_verdicts(tmp_path / "multi_run", [{"stage_id": "02-eval", "kind": "eval"}])
    assert len(multi_verdicts) == 2
    assert multi_verdicts[0]["long_context_recall"]["passed"] == 2
    assert multi_verdicts[0]["agent_verdict"]["regressed_envs"] == ["tool_call_json"]
    assert multi_verdicts[1]["long_context_recall"] is None
    assert multi_verdicts[1]["agent_verdict"] is None

    # Empty files + empty dicts emits no ghost verdict item.
    empty_dir = tmp_path / "empty_run" / "02-eval"
    empty_dir.mkdir(parents=True)
    (empty_dir / "quantized.json").write_text(
        json.dumps({"files": [], "long_context_recall": {}, "agent_verdict": {}}),
        encoding="utf-8",
    )
    assert pipeline_verdicts(tmp_path / "empty_run", [{"stage_id": "02-eval", "kind": "eval"}]) == []

