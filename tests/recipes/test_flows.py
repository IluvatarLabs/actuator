"""Unified 1-process pipeline and flows compatibility tests (zero GPU required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from actuator.audit.receipt import read_receipt, verify_receipt
from actuator.audit.shipgate import GateVerdict, ship_gate
from actuator.eval.heldout import HeldoutScore
from actuator.recipes import flows, pipeline
from actuator.recipes.flows import (
    EXIT_BLOCKED,
    EXIT_OK,
    FlowError,
    PipelineResult,
    StageRecord,
    baseline_cache_dir,
    claim_run_dir,
    refuse_before_spending,
    run_pipeline,
    validate_document,
)
from actuator.recipes.schema import parse_recipe

ROOT = Path(__file__).resolve().parents[2]
TINY_SFT = ROOT / "actuator" / "examples" / "tiny-sft.jsonl"
TINY_GRPO = ROOT / "examples" / "data" / "tiny-grpo.jsonl"


@pytest.fixture(autouse=True)
def _no_tokenizer_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run reads its model's chat template from the tokenizer (``appliance._template``);
    these runs fake training, so their model has none rather than one downloaded."""
    from actuator.adapters.trl import appliance

    monkeypatch.setattr(appliance, "_template", lambda _recipe: None)


@pytest.fixture(autouse=True)
def _no_model_download(monkeypatch: Any) -> None:
    """Every run's download phase fetches the model first; these runs train nothing."""
    monkeypatch.setattr(pipeline, "download", lambda recipe, *, on_bytes=None: None)
    monkeypatch.setattr(pipeline, "_download_total", lambda recipe: 0)


def _make_recipe(dataset: str | None = None, **over: Any):
    doc: dict[str, Any] = {
        "run": {"id": "pipe-test", "seed": 0},
        "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        "transform": {"kind": "sft", "dataset": dataset or str(TINY_SFT)},
        "budget": {"steps": 4},
        "lora": {},
        "report": "out/",
    }
    doc.update(over)
    return parse_recipe(doc, source="<pipe-test>")


# ---------------------------------------------------------------------------
# Validation, claim_run_dir overwrite, and flows facade parity
# ---------------------------------------------------------------------------


def test_flows_facade_reexports_pipeline_contract() -> None:
    assert flows.PipelineResult is PipelineResult
    assert flows.run_pipeline is run_pipeline
    assert flows.baseline_cache_dir is baseline_cache_dir
    assert flows.refuse_before_spending is refuse_before_spending
    assert flows.validate_document is validate_document


def test_claim_run_dir_refuses_existing_record_unless_overwrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    claim_run_dir(run_dir)
    (run_dir / "receipt.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FlowError, match="--overwrite"):
        claim_run_dir(run_dir, overwrite=False)

    claimed = claim_run_dir(run_dir, overwrite=True)
    assert claimed == run_dir
    assert not (run_dir / "receipt.json").exists()


def test_validate_document_accepts_valid_recipe_and_refuses_missing_file(tmp_path: Path) -> None:
    r = _make_recipe()
    validated, report = validate_document(r)
    assert validated == r
    assert report.ok is True

    missing = _make_recipe(dataset=str(tmp_path / "does-not-exist.jsonl"))
    with pytest.raises(FlowError, match="does not exist"):
        validate_document(missing)


def test_dry_run_is_strictly_read_only(tmp_path: Path) -> None:
    out_dir = tmp_path / "should-not-exist"
    r = _make_recipe()
    result = run_pipeline(r, out_dir=out_dir, dry_run=True)
    assert isinstance(result, PipelineResult)
    assert result.verdict == "dry_run"
    assert result.exit_code == EXIT_OK
    assert result.receipt_path is None
    assert result.artifact_path is None
    assert not out_dir.exists(), "dry_run must write zero files to disk"


# ---------------------------------------------------------------------------
# eval_mode="fast": unified 1-process path, < 30 row skip-split, advisory vs strict gate
# ---------------------------------------------------------------------------


def test_fast_pipeline_runs_in_single_process_and_writes_verifiable_receipt(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from actuator.adapters.trl import appliance

    monkeypatch.setattr(appliance, "refuse_unavailable", lambda _r: None)
    captured: dict[str, Any] = {}

    def fake_single_process(recipe, *, run_dir, **kwargs):
        captured["recipe"] = recipe
        captured["kwargs"] = kwargs
        n = len(kwargs["heldout_plan"]["rows"])
        base_h = HeldoutScore(
            metric="nll",
            values=tuple(2.5 for _ in range(n)),
            answers=tuple("base answer." for _ in range(min(5, n))),
            answers_eos=tuple(True for _ in range(min(5, n))),
        )
        trained_h = HeldoutScore(
            metric="nll",
            values=tuple(1.2 for _ in range(n)),
            answers=tuple("improved trained answer." for _ in range(min(5, n))),
            answers_eos=tuple(True for _ in range(min(5, n))),
        )
        gate = ship_gate({"heldout": (base_h, trained_h)}, strict_gate=kwargs["strict_gate"])
        adapter_dir = run_dir / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        return {
            "baseline_heldout": base_h,
            "trained_heldout": trained_h,
            "baseline_scores": {},
            "trained_scores": {},
            "final_completions": {},
            "canary_comparison": None,
            "judge_verdict": None,
            "control_summary": None,
            "training": {"steps": 4, "learning_rate": 2e-4},
            "gate": gate,
            "export": {
                "performed": True,
                "formats": ["adapter"],
                "certified": gate.certified,
                "blocked": gate.blocks_export,
                "path": str(adapter_dir),
                "digest": "sha256:abc",
                "files": ["adapter_config.json"],
                "exporter": "peft",
                "note": "saved LoRA adapter",
            },
            "numerics": {"device": "cpu", "dtype": "float32", "batch_size": 4},
            "stages": [StageRecord("train (native)", "completed", 0.1, "4 steps")],
        }

    monkeypatch.setattr(appliance, "run_single_process", fake_single_process)

    out_dir = tmp_path / "fast-run"
    result = run_pipeline(_make_recipe(), out_dir=out_dir)

    assert result.exit_code == EXIT_OK
    assert result.verdict == "improved"
    assert result.receipt_path == out_dir / "receipt.json"
    assert result.artifact_path == out_dir / "export-adapter"
    assert captured["kwargs"]["eval_mode"] == "fast"
    assert captured["kwargs"]["export_mode"] == "adapter"
    assert captured["kwargs"]["heldout_plan"] is not None
    # Auto-split created run_dir/data/unseen.jsonl from the 128-row tiny-sft.jsonl
    assert (out_dir / "data" / "train.jsonl").is_file()
    assert (out_dir / "data" / "unseen.jsonl").is_file()
    # Receipt verifies with zero integrity problems!
    receipt = read_receipt(out_dir)
    assert receipt["eval_mode"] == "fast"
    assert receipt["ship_gate"]["verdict"] == "improved"
    assert verify_receipt(out_dir, receipt) == ([], [])


def test_fast_pipeline_skips_auto_split_below_30_rows_with_advisory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from actuator.adapters.trl import appliance

    monkeypatch.setattr(appliance, "refuse_unavailable", lambda _r: None)
    tiny_file = tmp_path / "small.jsonl"
    tiny_file.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(12)),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_single_process(recipe, *, run_dir, **kwargs):
        captured["heldout_plan"] = kwargs["heldout_plan"]
        captured["dataset"] = recipe.transform.dataset
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="No checks ran.",
            checks=(),
            tolerance=0.0,
            strict_gate=False,
            verdict="inconclusive",
        )
        return {
            "baseline_heldout": None,
            "trained_heldout": None,
            "baseline_scores": {},
            "trained_scores": {},
            "final_completions": {},
            "canary_comparison": None,
            "judge_verdict": None,
            "control_summary": None,
            "training": {"steps": 4},
            "gate": gate,
            "export": {"performed": True, "formats": ["adapter"], "path": str(run_dir / "export-adapter")},
            "numerics": {"device": "cpu", "dtype": "float32", "batch_size": 4},
            "stages": [StageRecord("train (native)", "completed", 0.1, "4 steps")],
        }

    monkeypatch.setattr(appliance, "run_single_process", fake_single_process)

    out_dir = tmp_path / "small-run"
    result = run_pipeline(_make_recipe(dataset=str(tiny_file)), out_dir=out_dir)

    assert result.exit_code == EXIT_OK
    assert captured["heldout_plan"] is None
    assert captured["dataset"] == str(tiny_file)
    assert not (out_dir / "data").exists()
    assert result.receipt is not None
    assert result.receipt["data"]["split_advisory"]


def test_advisory_vs_strict_gate_exit_codes(tmp_path: Path, monkeypatch: Any) -> None:
    from actuator.adapters.trl import appliance

    monkeypatch.setattr(appliance, "refuse_unavailable", lambda _r: None)

    def fake_regressed(recipe, *, run_dir, **kwargs):
        n = len(kwargs["heldout_plan"]["rows"])
        base_h = HeldoutScore(
            metric="nll",
            values=tuple(1.0 for _ in range(n)),
            answers=tuple("clean answer." for _ in range(min(5, n))),
            answers_eos=tuple(True for _ in range(min(5, n))),
        )
        trained_h = HeldoutScore(
            metric="nll",
            values=tuple(4.0 for _ in range(n)),
            answers=tuple("worse answer." for _ in range(min(5, n))),
            answers_eos=tuple(True for _ in range(min(5, n))),
        )
        gate = ship_gate({"heldout": (base_h, trained_h)}, strict_gate=kwargs["strict_gate"])
        return {
            "baseline_heldout": base_h,
            "trained_heldout": trained_h,
            "baseline_scores": {},
            "trained_scores": {},
            "final_completions": {},
            "canary_comparison": None,
            "judge_verdict": None,
            "control_summary": None,
            "training": {"steps": 4},
            "gate": gate,
            "export": {
                "performed": not gate.blocks_export,
                "formats": [] if gate.blocks_export else ["adapter"],
                "certified": gate.certified,
                "blocked": gate.blocks_export,
                "path": None if gate.blocks_export else str(run_dir / "export-adapter"),
                "note": "blocked" if gate.blocks_export else "advisory export",
            },
            "numerics": {"device": "cpu", "dtype": "float32", "batch_size": 4},
            "stages": [StageRecord("train", "completed", 0.1, "4 steps")],
        }

    monkeypatch.setattr(appliance, "run_single_process", fake_regressed)

    # Default advisory mode: reports regressed honestly, still exports (exit 0).
    advisory = run_pipeline(_make_recipe(), out_dir=tmp_path / "adv", strict_gate=False)
    assert advisory.verdict == "regressed"
    assert advisory.exit_code == EXIT_OK
    assert advisory.artifact_path is not None

    # Opt-in --strict-gate: blocks export and returns EXIT_BLOCKED (2).
    strict = run_pipeline(_make_recipe(), out_dir=tmp_path / "strict", strict_gate=True)
    assert strict.verdict == "regressed"
    assert strict.exit_code == EXIT_BLOCKED
    assert strict.artifact_path is None


# ---------------------------------------------------------------------------
# eval_mode="none": skips split & eval cleanly
# ---------------------------------------------------------------------------


def test_no_eval_pipeline_skips_split_and_writes_clean_receipt(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from actuator.adapters.trl import appliance

    monkeypatch.setattr(appliance, "refuse_unavailable", lambda _r: None)
    captured: dict[str, Any] = {}

    def fake_no_eval(recipe, *, run_dir, **kwargs):
        captured["kwargs"] = kwargs
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="Evaluation skipped (eval_mode=none).",
            checks=(),
            tolerance=0.0,
            strict_gate=False,
            verdict="inconclusive",
        )
        return {
            "training": {"steps": 4},
            "gate": gate,
            "export": {"performed": True, "formats": ["adapter"], "path": str(run_dir / "export-adapter")},
            "stages": [StageRecord("train (native)", "completed", 0.1, "4 steps")],
            "control_summary": None,
        }

    monkeypatch.setattr(appliance, "run_single_process", fake_no_eval)

    out_dir = tmp_path / "no-eval"
    result = run_pipeline(_make_recipe(), out_dir=out_dir, eval_mode="none")
    assert result.exit_code == EXIT_OK
    assert result.verdict == "not_evaluated"
    assert captured["kwargs"]["eval_mode"] == "none"
    assert captured["kwargs"]["heldout_plan"] is None
    assert not (out_dir / "data").exists()
    assert result.receipt is not None and result.receipt["eval_mode"] == "none"


# ---------------------------------------------------------------------------
# Apple Silicon MLX native evaluate_pair dispatch
# ---------------------------------------------------------------------------


def test_fast_pipeline_dispatches_to_mlx_native_evaluate_pair(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import actuator.adapters.mlx as mlx_adapter

    monkeypatch.setattr(mlx_adapter, "mlx_unavailable", lambda _r=None: None)
    called: dict[str, Any] = {}

    def fake_train(recipe, run_dir, *, verbose=False):
        scored = run_dir / pipeline.SCORED_EXPORT
        scored.mkdir(parents=True, exist_ok=True)
        (scored / "config.json").write_text("{}", encoding="utf-8")
        return scored, {"steps": 4, "engine": "mlx"}

    def fake_eval_pair(base_model, plan, *, trained_model=None, adapter_path=None):
        called["base_model"] = base_model
        called["trained_model"] = trained_model
        n = len(plan["rows"])
        base = {
            "heldout": {
                "metric": "nll",
                "values": [2.2] * n,
                "answers": ["before."] * min(5, n),
                "scorer": "mlx_native",
            },
            "numerics": {"device": "mps", "engine": "mlx", "dtype": "affine4"},
        }
        trained = {
            "heldout": {
                "metric": "nll",
                "values": [1.1] * n,
                "answers": ["after."] * min(5, n),
                "scorer": "mlx_native",
            },
            "numerics": {"device": "mps", "engine": "mlx", "dtype": "affine4"},
        }
        return base, trained

    monkeypatch.setattr(mlx_adapter, "train_to_artifact", fake_train)
    monkeypatch.setattr(mlx_adapter, "evaluate_pair", fake_eval_pair)

    r = _make_recipe(training={"engine": "mlx"})
    out_dir = tmp_path / "mlx-fast"
    result = run_pipeline(r, out_dir=out_dir)

    assert result.exit_code == EXIT_OK
    assert result.verdict == "improved"
    assert called["base_model"] == r.model
    assert called["trained_model"] is not None
    assert (out_dir / "export-native").is_dir()
    assert result.receipt is not None
    assert verify_receipt(out_dir, result.receipt) == ([], [])


# ---------------------------------------------------------------------------
# _seams.py soft minor-version warnings vs hard missing-symbol refusal
# ---------------------------------------------------------------------------


def test_seams_warns_instead_of_refusing_on_minor_version_drift(monkeypatch: Any) -> None:
    from actuator.adapters.trl import _seams

    monkeypatch.setattr(
        _seams,
        "installed_versions",
        lambda: {"trl": "99.99.0", "transformers": "99.99.0", "torch": "99.99.0", "accelerate": "99.99.0"},
    )
    monkeypatch.setattr(_seams, "_check_structure", lambda: None)

    with pytest.warns(UserWarning, match="unpinned ML library minor versions"):
        report = _seams.check_seams()
    assert report.ok is False
    assert set(report.drifted) == {"trl", "transformers", "torch", "accelerate"}

    # Missing required Python symbol still fails loudly!
    def _fail_structure() -> None:
        raise _seams.SeamError("Required TRL/Transformers symbol missing: trl.SFTTrainer")

    monkeypatch.setattr(_seams, "_check_structure", _fail_structure)
    with pytest.raises(_seams.SeamError, match="trl.SFTTrainer"):
        _seams.check_seams()


def test_fast_pipeline_splits_hub_dataset_honors_eval_block_and_produces_verdict(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from actuator.adapters.trl import appliance
    from actuator.data import rows as data_rows

    monkeypatch.setattr(appliance, "refuse_unavailable", lambda _r: None)
    hub_rows = [{"prompt": f"question {i}", "completion": f"answer {i}"} for i in range(60)]
    seen_hub: list[tuple[str, str | None]] = []

    def fake_hub_validated(spec: str, kind: str | None = None, *, columns=None, prefer=None):
        seen_hub.append((spec, prefer))
        return data_rows.Validated(
            path=Path(spec),
            sha256="sha256:hubfixture",
            shape="prompt-completion",
            rows=list(hub_rows),
        )

    monkeypatch.setattr(data_rows, "hub_validated", fake_hub_validated)
    captured: dict[str, Any] = {}

    def fake_single_process(recipe, *, run_dir, **kwargs):
        captured["recipe"] = recipe
        captured["heldout_plan"] = kwargs["heldout_plan"]
        plan = kwargs["heldout_plan"]
        n = len(plan["rows"])
        k = plan["examples"]
        base_h = HeldoutScore(
            metric="nll",
            values=tuple(2.4 for _ in range(n)),
            answers=tuple("base." for _ in range(k)),
            answers_eos=tuple(True for _ in range(k)),
        )
        trained_h = HeldoutScore(
            metric="nll",
            values=tuple(1.1 for _ in range(n)),
            answers=tuple("trained." for _ in range(k)),
            answers_eos=tuple(True for _ in range(k)),
        )
        gate = ship_gate({"heldout": (base_h, trained_h)}, strict_gate=kwargs["strict_gate"])
        adapter_dir = run_dir / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        return {
            "baseline_heldout": base_h,
            "trained_heldout": trained_h,
            "baseline_scores": {},
            "trained_scores": {},
            "final_completions": {},
            "canary_comparison": None,
            "judge_verdict": None,
            "control_summary": None,
            "training": {"steps": recipe.budget.steps, "learning_rate": 2e-4},
            "gate": gate,
            "export": {
                "performed": True,
                "formats": ["adapter"],
                "certified": gate.certified,
                "blocked": gate.blocks_export,
                "path": str(adapter_dir),
                "digest": "sha256:abc",
                "files": ["adapter_config.json"],
                "exporter": "peft",
                "note": "saved LoRA adapter",
            },
            "numerics": {"device": "cpu", "dtype": "float32", "batch_size": 4},
            "stages": [StageRecord("train (native)", "completed", 0.1, "steps")],
        }

    monkeypatch.setattr(appliance, "run_single_process", fake_single_process)

    recipe = parse_recipe(
        {
            "run": {"id": "hub-catalog-test", "seed": 7},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": "HuggingFaceH4/no_robots"},
            "budget": {"epochs": 1},
            "lora": {},
            "eval": {
                "mode": "fast",
                "heldout_fraction": 0.2,
                "generation_samples": 8,
                "strict_gate": False,
            },
            "report": "out/",
        },
        source="<catalog-hub>",
    )
    assert recipe.preserve == []
    assert recipe.budget.steps is None

    out_dir = tmp_path / "hub-run"
    result = run_pipeline(recipe, out_dir=out_dir)

    assert seen_hub == [("HuggingFaceH4/no_robots", "sft")]
    assert result.exit_code == EXIT_OK
    assert result.verdict == "improved"
    assert captured["heldout_plan"] is not None
    assert len(captured["heldout_plan"]["rows"]) == 12
    assert captured["heldout_plan"]["examples"] == 8
    assert captured["recipe"].budget.steps is not None and captured["recipe"].budget.steps > 0
    split_record = json.loads((out_dir / "data" / "split.json").read_text(encoding="utf-8"))
    assert split_record["source"]["path"] == "HuggingFaceH4/no_robots"
    assert split_record["fractions"]["unseen"] == pytest.approx(0.2)
    receipt = read_receipt(out_dir)
    assert receipt["heldout"] is not None
    assert len(receipt["heldout"]["examples"]) == 8
    assert receipt["ship_gate"]["verdict"] == "improved"
    assert any(o["probe"] == "heldout" for o in receipt["preserved"])
    assert verify_receipt(out_dir, receipt) == ([], [])

    # Guard < MIN_SPLIT_ROWS still skips splitting even when heldout_fraction is declared.
    small_file = tmp_path / "small-eval.jsonl"
    small_file.write_text(
        "".join(json.dumps({"prompt": f"p{i}", "completion": f"c{i}"}) + "\n" for i in range(15)),
        encoding="utf-8",
    )
    small_recipe = parse_recipe(
        {
            "run": {"id": "small-frac", "seed": 1},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": str(small_file)},
            "budget": {"steps": 2},
            "lora": {},
            "eval": {"mode": "fast", "heldout_fraction": 0.2, "generation_samples": 8},
            "report": "out/",
        }
    )
    # The recipe asks for the check (eval.heldout_fraction): the share is kept as asked, raised
    # to the fewest a verdict can come from (heldout.held_back), never a run that quietly makes
    # no check: 0.2 of 15 is 3, so 5 are held back.
    assert pipeline.plan_held_out(small_recipe).counts()["unseen"] == 5

    # select_best=True clamps extreme heldout_fraction so dev + unseen < total cleanly.
    clamp_recipe = parse_recipe(
        {
            "run": {"id": "clamp-select-best", "seed": 1},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": str(small_file)},
            "training": {"select_best": True},
            "budget": {"steps": 2},
            "lora": {},
            "eval": {"mode": "fast", "heldout_fraction": 0.95},
            "report": "out/",
        }
    )
    clamped_dir = tmp_path / "clamped-split"
    clamped, clamped_advisory = pipeline.write_held_out(
        clamp_recipe, pipeline.plan_held_out(clamp_recipe), clamped_dir
    )
    assert clamped_advisory is None
    assert (clamped_dir / "data" / "dev.jsonl").is_file()
    assert (clamped_dir / "data" / "unseen.jsonl").is_file()
    assert (clamped_dir / "data" / "train.jsonl").read_text(encoding="utf-8").strip() != ""
    assert clamped.transform.dataset == str(clamped_dir / "data" / "train.jsonl")


def test_validate_document_refuses_too_few_distinct_examples_for_asked_check(
    tmp_path: Path,
) -> None:
    """validate_document enforces the same too-few-distinct-examples refusal as actuator run."""
    tiny = tmp_path / "tiny.jsonl"
    tiny.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(12)),
        encoding="utf-8",
    )
    recipe = parse_recipe(
        {
            "run": {"id": "val-tiny"},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": str(tiny)},
            "budget": {"steps": 1},
            "lora": {},
            "preserve": [{"probe": "heldout", "setpoint": "no-regression"}],
            "report": "out/",
        }
    )
    with pytest.raises(FlowError, match="at least 30 distinct"):
        validate_document(recipe)

    # Repeated copies of fewer than 30 distinct examples are also refused by validate_document.
    repeated = tmp_path / "repeated.jsonl"
    repeated.write_text(
        "".join(
            json.dumps({"prompt": f"q{i % 10}", "completion": f"a{i % 10}"}) + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    rep_recipe = parse_recipe(
        {
            "run": {"id": "val-rep"},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": str(repeated)},
            "budget": {"steps": 1},
            "lora": {},
            "preserve": [{"probe": "heldout", "setpoint": "no-regression"}],
            "report": "out/",
        }
    )
    with pytest.raises(FlowError, match="10 distinct"):
        validate_document(rep_recipe)


def test_heldout_floor_note_and_no_eval_row_count(tmp_path: Path) -> None:
    """User-typed eval.heldout_fraction raised to the 5-row floor emits a plain-English note, and
    eval_mode=none counts local examples without writing a split folder."""
    from actuator.recipes import pipeline

    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n" for i in range(100)),
        encoding="utf-8",
    )
    floor_recipe = parse_recipe(
        {
            "run": {"id": "floor-note"},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": str(data)},
            "budget": {"steps": 1},
            "lora": {},
            "eval": {"mode": "fast", "heldout_fraction": 0.01},
            "report": "out/",
        }
    )
    held = pipeline.plan_held_out(floor_recipe)
    assert held is not None
    assert held.counts()["unseen"] == 5
    assert held.advisory is not None
    assert "0.01" in held.advisory and "5" in held.advisory
    summary = pipeline.check_summary(floor_recipe, held)
    assert any("below the 5" in line for line in summary)

    no_eval_recipe = parse_recipe(
        {
            "run": {"id": "no-eval-count"},
            "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "transform": {"kind": "sft", "dataset": str(data)},
            "budget": {"steps": 1},
            "lora": {},
            "eval_mode": "none",
            "preserve": [],
            "report": "out/",
        }
    )
    no_eval_held = pipeline.plan_held_out(no_eval_recipe)
    assert no_eval_held is not None
    assert no_eval_held.write is False
    assert no_eval_held.counts()["rows"] == 100
    assert no_eval_held.counts()["unseen"] == 0
    out_dir = tmp_path / "no-eval-run"
    written_recipe, _ = pipeline.write_held_out(no_eval_recipe, no_eval_held, out_dir)
    assert written_recipe.transform.dataset == str(data)
    assert not (out_dir / "data").exists()


