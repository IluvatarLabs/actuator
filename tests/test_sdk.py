"""Tests for the top-level Python SDK (``actuator/__init__.py``)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import actuator

REPO = Path(__file__).resolve().parents[1]


def test_import_actuator_is_lazy_and_zero_torch() -> None:
    """``import actuator`` and lazy control re-exports must never pull torch eagerly."""
    code = (
        "import sys, actuator\n"
        "heavy_after_import = [m for m in ('torch', 'transformers', 'trl', 'datasets', 'peft', 'pydantic', 'yaml') if m in sys.modules]\n"
        "assert not heavy_after_import, f'eager imports on import actuator: {heavy_after_import}'\n"
        "from actuator import (\n"
        "    ControlConfig,\n"
        "    LongContextClient,\n"
        "    LongContextConfig,\n"
        "    OpenDBSAConfig,\n"
        "    attach_control,\n"
        "    disable_open_dbsa,\n"
        "    enable_open_dbsa,\n"
        "    multidoc_reward_fn,\n"
        "    patch_chunked_moe_mlp,\n"
        "    score_multidoc_response,\n"
        "    unpatch_chunked_moe_mlp,\n"
        ")\n"
        "from actuator.adapters.trl import fastpath\n"
        "assert ControlConfig.none().is_active is False\n"
        "assert callable(attach_control)\n"
        "assert LongContextClient is not None and LongContextConfig is not None\n"
        "assert fastpath.OpenDBSAConfig is OpenDBSAConfig\n"
        "assert fastpath.enable_open_dbsa is enable_open_dbsa\n"
        "assert fastpath.disable_open_dbsa is disable_open_dbsa\n"
        "assert fastpath.patch_chunked_moe_mlp is patch_chunked_moe_mlp\n"
        "assert fastpath.unpatch_chunked_moe_mlp is unpatch_chunked_moe_mlp\n"
        "assert callable(score_multidoc_response) and callable(multidoc_reward_fn)\n"
        "assert 'patch_qwen4_qsa_fastpath' in actuator.__all__\n"
        "assert 'unpatch_qwen4_qsa_fastpath' in actuator.__all__\n"
        "heavy_after_exports = [m for m in ('torch', 'triton', 'transformers', 'trl', 'datasets', 'peft', 'pydantic', 'yaml') if m in sys.modules]\n"
        "assert not heavy_after_exports, f'eager heavy imports on lazy exports: {heavy_after_exports}'\n"
        "assert actuator.eval is actuator.evaluate\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert proc.stdout.strip() == "OK"


def test_sdk_lazy_qsa_fastpath_exports() -> None:
    pytest.importorskip("torch")
    from actuator.adapters.trl import fastpath

    assert actuator.patch_qwen4_qsa_fastpath is fastpath.patch_qwen4_qsa_fastpath
    assert actuator.unpatch_qwen4_qsa_fastpath is fastpath.unpatch_qwen4_qsa_fastpath


def test_sdk_train_dry_run_is_read_only_and_returns_run_result(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "sample.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"Question {i}", "completion": f"Answer {i}"}) + "\n"
            for i in range(40)
        ),
        encoding="utf-8",
    )
    target = tmp_path / "sdk-out"
    # A model that fits on any machine the suite runs on (a 7 GB Mac runner included), so the
    # dry run's own memory check never decides this test.
    model = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    res = actuator.train(
        data=data,
        model=model,
        preset="balanced",
        eval_mode="judge:openai/gpt-4o-mini",
        export_mode="adapter",
        strict_gate=False,
        canary=True,
        preserve_kl=0.05,
        out=target,
        overwrite=True,
        dry_run=True,
    )
    assert isinstance(res, actuator.RunResult)
    assert res.exit_code == 0
    assert res.verdict.status == "dry_run"
    assert not target.exists(), "dry_run=True must not touch disk"
    assert res.recipe is not None
    doc = yaml.safe_load(res.recipe)
    assert doc["model"].startswith(model)
    assert doc["judge"] == "openai/gpt-4o-mini"
    assert doc["canary"] is True
    assert doc["control"]["preserve"]["kl_coef"] == pytest.approx(0.05)


def test_sdk_run_supports_recipe_object_single_process_fast_path(
    tmp_path: Path, monkeypatch
) -> None:
    from actuator.cli import launch

    called: list[dict] = []

    def fake_pipeline(recipe, **kwargs):
        called.append({"recipe": recipe, **kwargs})
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        receipt = {
            "ship_gate": {
                "status": "certified",
                "verdict": "improved",
                "certified": True,
                "blocks_export": False,
                "reason": "Held-out loss improved significantly.",
                "checks": [{"probe": "heldout", "verdict": "held", "improved": True}],
            },
            "heldout": {
                "examples": [
                    {"prompt": "Hi", "original": "old", "trained": "new", "reference": "new"}
                ],
            },
        }
        (out_dir / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return SimpleNamespace(exit_code=0, receipt=receipt)

    monkeypatch.setattr(launch, "_pipeline_runner", lambda: fake_pipeline)
    fake_recipe = SimpleNamespace(model="Qwen/Qwen3-4B", report=str(tmp_path / "sdk-run"))
    result = actuator.run(
        fake_recipe,
        out=tmp_path / "sdk-run",
        overwrite=True,
        eval_mode="fast",
        canary=True,
    )
    assert result.exit_code == 0
    assert result.verdict.status == "improved"
    assert result.verdict.certified is True
    assert result.verdict.blocks_export is False
    assert len(result.verdict.samples) == 1
    assert called[0]["overwrite"] is True
    assert called[0]["canary"] is True


def test_sdk_run_dry_run_accepts_catalog_id_and_mapping(tmp_path: Path) -> None:
    data = tmp_path / "my-data.jsonl"  # a dry run reads a local dataset: it must exist
    data.write_text(
        "".join(json.dumps({"prompt": f"Q{i}", "completion": f"A{i}"}) + "\n" for i in range(40)),
        encoding="utf-8",
    )
    # By catalog ID
    res_cat = actuator.run("sft/qwen3-4b-qlora", out=tmp_path / "cat", dry_run=True)
    assert res_cat.exit_code == 0
    assert not (tmp_path / "cat").exists()
    assert "Qwen/Qwen3-4B" in (res_cat.recipe or "")

    # By dict mapping
    res_dict = actuator.run(
        {
            "run": {"id": "dict-test", "seed": 1},
            "model": "Qwen/Qwen3-4B",
            "transform": {"kind": "sft", "dataset": str(data)},
            "budget": {"steps": 10},
        },
        out=tmp_path / "dict-out",
        eval_mode="none",
        dry_run=True,
    )
    assert res_dict.exit_code == 0
    assert not (tmp_path / "dict-out").exists()
    parsed = yaml.safe_load(res_dict.recipe or "")
    assert parsed["eval_mode"] == "none"


def test_verdict_from_receipt_variants() -> None:
    # Advisory regressed (does NOT block export by default)
    v_adv = actuator.Verdict.from_receipt(
        {
            "ship_gate": {
                "status": "regressed",
                "verdict": "regressed",
                "certified": False,
                "blocks_export": False,
                "reason": "Held-out NLL worsened.",
                "checks": [{"probe": "heldout", "verdict": "regressed"}],
            }
        }
    )
    assert v_adv.status == "regressed"
    assert v_adv.certified is False
    assert v_adv.blocks_export is False

    # Generation warning (EOS/repetition loop)
    v_gen = actuator.Verdict.from_receipt(
        {
            "ship_gate": {
                "status": "generation_warning",
                "certified": False,
                "blocks_export": True,
                "reason": "Repetition loop detected on greedy generations.",
                "checks": [{"probe": "heldout", "verdict": "generation_warning"}],
            }
        }
    )
    assert v_gen.status == "generation_warning"
    assert v_gen.blocks_export is True

    # Empty receipt
    assert actuator.Verdict.from_receipt(None).status == "not_evaluated"


def test_sdk_export_gguf_delegates_to_artifact_cli(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    converter = tmp_path / "stub_conv.py"
    converter.write_text(
        "import sys\n"
        "args = sys.argv[1:]\n"
        f"open(args[args.index('--outfile') + 1], 'wb').write({(b'GGUF' + struct.pack('<IQQ', 3, 1, 0))!r})\n",
        encoding="utf-8",
    )
    out = tmp_path / "gguf-out"
    exported = actuator.export(model, out=out, gguf="f16", converter=str(converter))
    assert isinstance(exported, actuator.ExportResult)
    assert exported.exit_code == 0
    assert exported.format == "gguf"
    assert "model.gguf" in exported.files
    assert "Modelfile" in exported.files


def test_control_config_to_dict_is_yaml_safe_for_sdk_train(tmp_path: Path) -> None:
    import yaml

    cfg = actuator.ControlConfig.from_dict(
        {"safety": {"interlock": True}, "preserve": {"kl_coef": 0.05}}
    )
    dumped = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
    assert "reciprocal" in dumped

    data = tmp_path / "rows.jsonl"
    data.write_text(
        "\n".join(
            f'{{"prompt": "Q{i}", "completion": "A{i}"}}'
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    run = actuator.train(
        data,
        model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        steps=2,
        eval_mode="none",
        control=cfg,
        out=tmp_path / "sdk-dry",
        dry_run=True,
    )
    assert run.exit_code == 0
