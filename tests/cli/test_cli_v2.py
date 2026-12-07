"""Comprehensive tests for Actuator v2 CLI: 10-verb help, flags, read-only dry-run,
recipes catalog list/fetch, agent-docs, ML-native control flags, and 1-process launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from actuator.cli import launch
from actuator.cli._main import (
    EXIT_OK,
    EXIT_REFUSED,
    MORE_COMMANDS,
    PRIMARY_COMMANDS,
    build_parser,
    main,
    parse_control_flags,
    resolve_eval_flags,
)
from actuator.control import ControlConfig
from actuator.errors import ActuatorRefusal

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Clean 10-verb --help and removed v1 commands
# ---------------------------------------------------------------------------


def test_help_displays_exact_10_primary_verbs_and_more_commands() -> None:
    expected_primary = (
        "ui",
        "train",
        "run",
        "chat",
        "export",
        "eval",
        "push",
        "merge",
        "recipes",
        "doctor",
    )
    assert tuple(name for name, _ in PRIMARY_COMMANDS) == expected_primary
    more_names = {name for name, _ in MORE_COMMANDS}
    for cmd in ("abliterate", "data", "serve", "stop", "resume", "explain", "agent-docs"):
        assert cmd in more_names

    help_text = build_parser().format_help()
    assert "Primary commands:" in help_text
    assert "More commands:" in help_text
    primary_section, more_section = help_text.split("More commands:", 1)
    for verb in expected_primary:
        assert f"  {verb} " in primary_section, f"{verb!r} missing from Primary commands section"
    for verb in ("abliterate", "data", "serve", "stop", "resume", "explain", "agent-docs"):
        assert f"  {verb} " in more_section, f"{verb!r} missing from More commands section"

    # Zero deleted v1 verbs
    for deleted in ("run-workflow", "import-native-run", "workflow-template", "lock", "packs", "init"):
        assert f"  {deleted} " not in help_text


def test_cli_version_flag_prints_version_and_exits_zero(capsys) -> None:
    import actuator

    assert main(["--version"]) == EXIT_OK
    out = capsys.readouterr().out.strip()
    assert actuator.__version__ in out
    assert out == f"actuator {actuator.__version__}"


@pytest.mark.parametrize(
    "deleted_cmd",
    ["run-workflow", "import-native-run", "workflow-template", "lock", "packs", "init"],
)
def test_removed_v1_subcommands_are_refused(deleted_cmd: str, capsys) -> None:
    code = main([deleted_cmd])
    assert code == EXIT_REFUSED
    assert capsys.readouterr().err


# ---------------------------------------------------------------------------
# 2. Evaluation, export, overwrite, and ML-native control flags
# ---------------------------------------------------------------------------


def test_eval_flags_and_aliases_parse_and_resolve_cleanly() -> None:
    parser = build_parser()

    for cmd in ("train", "run"):
        target = ["data.jsonl"] if cmd == "train" else ["recipe.yaml"]

        # Default eval_mode is fast
        ns = parser.parse_args([cmd, *target])
        mode, judge, _ = resolve_eval_flags(ns)
        assert mode == "fast" and judge is None

        # Explicit fast / strict / none
        for explicit in ("fast", "strict", "none"):
            ns = parser.parse_args([cmd, *target, "--eval", explicit])
            assert resolve_eval_flags(ns)[0] == explicit

        # --no-eval alias -> none
        ns = parser.parse_args([cmd, *target, "--no-eval"])
        assert resolve_eval_flags(ns)[0] == "none"

        # --verify-export alias -> strict
        ns = parser.parse_args([cmd, *target, "--verify-export"])
        assert resolve_eval_flags(ns)[0] == "strict"

        # --eval judge:<model>
        ns = parser.parse_args([cmd, *target, "--eval", "judge:openai/gpt-4o-mini"])
        mode, judge, _ = resolve_eval_flags(ns)
        assert mode == "fast" and judge == "openai/gpt-4o-mini"

        # --strict-gate, --export, --canary, --overwrite
        ns = parser.parse_args(
            [cmd, *target, "--strict-gate", "--export", "merged", "--canary", "--overwrite"]
        )
        assert ns.strict_gate is True
        assert ns.export_mode == "merged"
        assert ns.canary is True
        assert ns.overwrite is True

        # Conflicting eval aliases refused
        conflict = parser.parse_args([cmd, *target, "--no-eval", "--verify-export"])
        with pytest.raises(ActuatorRefusal):
            resolve_eval_flags(conflict)


def test_ml_native_control_flags_compile_to_valid_control_config() -> None:
    parser = build_parser()

    # Omitted by default
    plain = parser.parse_args(["train", "data.jsonl"])
    assert parse_control_flags(plain) is None

    # Active control flags -> directly consumable by ControlConfig.from_dict()
    ns = parser.parse_args(
        [
            "train",
            "data.jsonl",
            "--preserve-kl",
            "0.05",
            "--replay-mix",
            "general.jsonl:0.15",
            "--adaptive-kl",
            "0.08",
            "--early-stop",
        ]
    )
    ctrl_dict = parse_control_flags(ns)
    assert ctrl_dict is not None
    assert ctrl_dict["replay_dataset"] == "general.jsonl"
    cfg = ControlConfig.from_dict(ctrl_dict)
    assert cfg.is_active
    assert cfg.preserve is not None
    assert cfg.preserve.kl_coef == pytest.approx(0.05)
    assert cfg.preserve.replay_ratio == pytest.approx(0.15)
    assert cfg.adaptive_kl is not None
    assert cfg.adaptive_kl.target == pytest.approx(0.08)
    assert ns.early_stop is True

    # Dead --adaptive-entropy flag was removed and must be rejected by CLI parser
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "data.jsonl", "--adaptive-entropy", "0.2"])
    assert main(["train", "data.jsonl", "--adaptive-entropy", "0.2"]) == EXIT_REFUSED

    # Invalid replay ratio or negative preserve-kl refused
    bad_replay = parser.parse_args(["train", "data.jsonl", "--replay-mix", "general.jsonl:1.5"])
    with pytest.raises(ActuatorRefusal):
        parse_control_flags(bad_replay)

    bad_kl = parser.parse_args(["train", "data.jsonl", "--preserve-kl", "-0.1"])
    with pytest.raises(ActuatorRefusal):
        parse_control_flags(bad_kl)


def test_early_stop_flag_wires_real_trl_early_stopping_patience(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "train.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"Q{i}", "completion": f"A{i}"}) + "\n" for i in range(40)
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "train",
            str(data),
            "--model",
            "Qwen/Qwen3-4B",
            "--early-stop",
            "--out",
            str(tmp_path / "never-written"),
            "--dry-run",
        ]
    )
    assert code == EXIT_OK
    parsed = yaml.safe_load(capsys.readouterr().out)
    assert parsed["training"]["select_best"] is True
    assert parsed["training"]["early_stopping_patience"] == 3
    assert "early_stop" not in (parsed.get("control") or {})


# ---------------------------------------------------------------------------
# 3. Strictly read-only --dry-run (zero disk mutation!)
# ---------------------------------------------------------------------------


def test_train_dry_run_is_strictly_read_only_and_emits_runnable_yaml(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "train.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"Q{i}", "completion": f"A{i}"}) + "\n" for i in range(40)
        ),
        encoding="utf-8",
    )
    target_out = tmp_path / "should-not-be-created"

    code = main(
        [
            "train",
            str(data),
            "--model",
            "Qwen/Qwen3-4B",
            "--eval",
            "fast",
            "--export",
            "adapter",
            "--canary",
            "--preserve-kl",
            "0.05",
            "--out",
            str(target_out),
            "--dry-run",
        ]
    )
    assert code == EXIT_OK
    # Strictly read-only: neither --out nor default runs/ directory was created!
    assert not target_out.exists(), "train --dry-run mutated disk by creating --out"
    assert not (tmp_path / "runs").exists(), "train --dry-run mutated disk by creating runs/"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["train.jsonl"]

    stdout = capsys.readouterr().out
    parsed = yaml.safe_load(stdout)
    assert isinstance(parsed, dict)
    assert parsed["model"].startswith("Qwen/Qwen3-4B")
    assert parsed["transform"]["dataset"] == str(data)
    assert parsed["eval_mode"] == "fast"
    assert parsed["export_mode"] == "adapter"
    assert parsed["canary"] is True
    assert parsed["control"]["preserve"]["kl_coef"] == pytest.approx(0.05)


def test_run_dry_run_is_strictly_read_only(tmp_path: Path, capsys) -> None:
    catalog_recipe = REPO / "recipes" / "catalog" / "sft" / "qwen3-4b-qlora.yaml"
    out_dir = tmp_path / "never-created"
    code = main(
        [
            "run",
            str(catalog_recipe),
            "--out",
            str(out_dir),
            "--no-eval",
            "--export",
            "merged",
            "--dry-run",
        ]
    )
    assert code == EXIT_OK
    assert not out_dir.exists()
    parsed = yaml.safe_load(capsys.readouterr().out)
    assert parsed["eval_mode"] == "none"
    assert parsed["export_mode"] == "merged"
    assert parsed["report"] == str(out_dir)


# ---------------------------------------------------------------------------
# 4. actuator recipes list & fetch
# ---------------------------------------------------------------------------


def test_recipes_list_and_fetch_work_against_catalog(tmp_path: Path, capsys) -> None:
    # Default overview
    assert main(["recipes"]) == EXIT_OK
    overview = capsys.readouterr().out
    assert "actuator recipes list" in overview

    # Full JSON listing
    assert main(["recipes", "list", "--json"]) == EXIT_OK
    listing = json.loads(capsys.readouterr().out)
    assert listing["count"] >= 30
    assert "sft" in listing["categories"]

    # Filtered by category
    assert main(["recipes", "list", "--category", "rl", "--json"]) == EXIT_OK
    rl_listing = json.loads(capsys.readouterr().out)
    assert rl_listing["count"] >= 4
    assert all(r["category"] == "rl" for r in rl_listing["recipes"])

    # Invalid category refused
    assert main(["recipes", "list", "--category", "nonexistent"]) == EXIT_REFUSED
    assert "Unknown catalog category" in capsys.readouterr().err

    # Fetch to stdout by full id
    assert main(["recipes", "fetch", "sft/qwen3-4b-qlora"]) == EXIT_OK
    yaml_text = capsys.readouterr().out
    doc = yaml.safe_load(yaml_text)
    assert doc["model"] == "Qwen/Qwen3-4B"

    # Fetch by unique stem to file + overwrite guard
    dest = tmp_path / "my-sft.yaml"
    assert main(["recipes", "fetch", "qwen3-4b-qlora", "--out", str(dest)]) == EXIT_OK
    assert dest.is_file()
    assert yaml.safe_load(dest.read_text(encoding="utf-8"))["model"] == "Qwen/Qwen3-4B"

    # Existing file refused without --overwrite
    capsys.readouterr()
    assert main(["recipes", "fetch", "sft/qwen3-4b-qlora", "--out", str(dest)]) == EXIT_REFUSED
    assert "--overwrite" in capsys.readouterr().err

    # Allowed with --overwrite
    assert (
        main(["recipes", "fetch", "sft/qwen3-4b-qlora", "--out", str(dest), "--overwrite"])
        == EXIT_OK
    )

    # Unknown id refused cleanly
    assert main(["recipes", "fetch", "sft/no-such-recipe"]) == EXIT_REFUSED


# ---------------------------------------------------------------------------
# 5. actuator agent-docs
# ---------------------------------------------------------------------------


def test_agent_docs_is_deterministic_and_complete(capsys) -> None:
    assert main(["agent-docs"]) == EXIT_OK
    first = capsys.readouterr().out
    assert main(["agent-docs"]) == EXIT_OK
    second = capsys.readouterr().out
    assert first == second

    for token in (
        "actuator train",
        "actuator run",
        "actuator recipes",
        "actuator.train(",
        "ControlConfig",
        "env:python-exec",
        "env:context-compaction",
        "fast_qsa",
        "vf:",
        "harbor:",
        "judge:",
        "--preserve-kl",
        "--replay-mix",
        "--adaptive-kl",
        "--early-stop",
        "--eval fast",
        "--strict-gate",
        "--overwrite",
    ):
        assert token in first, f"{token!r} missing from agent-docs output"

    assert main(["agent-docs", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "actuator.agent-docs/v1"
    assert len(payload["primary_commands"]) == 10
    assert "env:context-compaction" in payload["rl_environments"]["builtin"]
    for export_name in (
        "actuator.LongContextClient",
        "actuator.LongContextConfig",
        "actuator.OpenDBSAConfig",
        "actuator.enable_open_dbsa",
        "actuator.disable_open_dbsa",
        "actuator.patch_qwen4_qsa_fastpath",
        "actuator.unpatch_qwen4_qsa_fastpath",
    ):
        assert export_name in payload["sdk"], export_name


# ---------------------------------------------------------------------------
# 6. launch.py 1-process fast path vs subprocess isolation
# ---------------------------------------------------------------------------


def _fake_recipe(
    *,
    engine: str = "actuator",
    eval_mode: str = "fast",
    use_vllm: bool = False,
    vllm_mode: str = "colocate",
    kind: str = "sft",
) -> Any:
    return SimpleNamespace(
        model="Qwen/Qwen3-4B",
        quantization=None,
        lora=SimpleNamespace(r=16),
        eval_mode=eval_mode,
        strict_gate=False,
        export_mode="adapter",
        canary=False,
        judge=None,
        report="runs/test",
        transform=SimpleNamespace(kind=kind, dataset="d.jsonl", environment=None, backend="trl"),
        trainer_settings=SimpleNamespace(
            engine=engine,
            device=None,
            dtype=None,
            use_vllm=use_vllm,
            vllm_mode=vllm_mode,
            distill_on_policy=False,
        ),
    )


def test_needs_subprocess_only_for_multi_gpu_unsloth_strict_or_vllm_server() -> None:
    fast_recipe = _fake_recipe(engine="actuator", eval_mode="fast")
    assert not launch.needs_subprocess(fast_recipe, argparse.Namespace(gpus=1, eval_mode="fast"))
    assert not launch.needs_subprocess(fast_recipe, argparse.Namespace(gpus=1, no_eval=True))
    assert not launch.needs_subprocess(fast_recipe, argparse.Namespace(gpus=1, eval_mode="none"))

    # Multi-GPU requires accelerate launch subprocess
    assert launch.needs_subprocess(fast_recipe, argparse.Namespace(gpus=2, eval_mode="fast"))
    # Unsloth requires fresh process with UNSLOTH_FIRST import ordering
    assert launch.needs_subprocess(
        _fake_recipe(engine="unsloth"), argparse.Namespace(gpus=1, eval_mode="fast")
    )
    # --eval strict / --verify-export requires fresh-process export verification
    assert launch.needs_subprocess(fast_recipe, argparse.Namespace(gpus=1, eval_mode="strict"))
    assert launch.needs_subprocess(fast_recipe, argparse.Namespace(gpus=1, verify_export=True))
    assert launch.needs_subprocess(
        _fake_recipe(eval_mode="strict"), argparse.Namespace(gpus=1)
    )
    # Dedicated vLLM server GPU requires server subprocess
    assert launch.needs_subprocess(
        _fake_recipe(kind="grpo", use_vllm=True, vllm_mode="server"),
        argparse.Namespace(gpus=1, eval_mode="fast"),
    )


def test_relaunch_runs_single_process_pipeline_directly(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []

    def fake_run_pipeline(recipe, **kwargs):
        calls.append({"recipe": recipe, **kwargs})
        return SimpleNamespace(exit_code=0, blocked=False)

    monkeypatch.setattr(launch, "_pipeline_runner", lambda: fake_run_pipeline)
    monkeypatch.setattr(launch, "pin_one_card", lambda **_kw: None)
    monkeypatch.setattr(launch, "check", lambda *_a, **_kw: [])
    monkeypatch.setattr(launch, "_refuse_before_spending", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch, "check_before_download", lambda *_a, **_kw: None)

    recipe = _fake_recipe(engine="actuator", eval_mode="fast")
    args = argparse.Namespace(
        out=str(tmp_path / "run1"),
        gpus=1,
        eval_mode="fast",
        strict_gate=False,
        export_mode="adapter",
        canary=True,
        judge=None,
        overwrite=True,
        dry_run=False,
        verbose=True,
    )
    code = launch.relaunch(args, recipe)
    assert code == EXIT_OK
    assert len(calls) == 1
    assert calls[0]["out_dir"] == tmp_path / "run1"
    assert calls[0]["overwrite"] is True
    assert calls[0]["eval_mode"] == "fast"
    assert calls[0]["canary"] is True


def test_vllm_server_uses_trainer_settings_batch_and_validates_gpu_util(monkeypatch) -> None:
    from actuator.errors import ActuatorRefusal
    from actuator.recipes.hardware import SERVER_VLLM_SHARE

    # 1) Invalid vllm_gpu_memory_utilization values are refused up front in launch.check().
    for bad_util in (True, False, 0, -0.1, 1.05, float("nan"), float("inf"), "0.8"):
        bad_recipe = _fake_recipe(kind="grpo", use_vllm=True, vllm_mode="server")
        bad_recipe.trainer_args = {"vllm_gpu_memory_utilization": bad_util}
        with pytest.raises(ActuatorRefusal, match="vllm_gpu_memory_utilization"):
            launch.check(bad_recipe, 1)

    # 2) _vllm_server handles stubs with trainer_settings only (no .training attr),
    #    reads per_device_train_batch_size from trainer_settings, and matches SERVER_VLLM_SHARE.
    captured_cmds: list[list[str]] = []

    class _FakeProc:
        def poll(self):
            return None

    def _fake_popen(cmd, **_kw):
        captured_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(launch, "_refuse_taken_port", lambda: None)
    monkeypatch.setattr(launch, "_wait_until_up", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch, "_stop", lambda *_a, **_kw: None)
    monkeypatch.setattr(launch.subprocess, "Popen", _fake_popen)

    stub_recipe = _fake_recipe(kind="grpo", use_vllm=True, vllm_mode="server")
    stub_recipe.trainer_settings.per_device_train_batch_size = 4
    stub_recipe.trainer_args = {"num_generations": 8}
    assert not hasattr(stub_recipe, "training")

    with launch._vllm_server(stub_recipe, "GPU-0", plain=True):
        pass

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert cmd[cmd.index("--max-num-seqs") + 1] == "128"
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == str(SERVER_VLLM_SHARE)
    assert SERVER_VLLM_SHARE == 0.80

    # Explicit valid override passes through verbatim.
    stub_recipe.trainer_args["vllm_gpu_memory_utilization"] = 0.65
    with launch._vllm_server(stub_recipe, "GPU-0", plain=True):
        pass
    assert captured_cmds[1][captured_cmds[1].index("--gpu-memory-utilization") + 1] == "0.65"
