"""``actuator train``: the first command of the README's command-line steps."""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

import pytest

from actuator.audit.provenance import config_digest
from actuator.audit.receipt import read_receipt
from actuator.cli import main
from actuator.cli._main import EXIT_BLOCKED, EXIT_OK, EXIT_REFUSED
from actuator.recipes.compile import compile_recipe
from actuator.recipes.schema import load_recipe

ROOT = Path(__file__).resolve().parents[2]
MODEL = (
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    "@4b10ebee6e13a2669155516652960f50984399fd"
)


@pytest.mark.trl
def test_train_runs_exactly_the_recipe_it_wrote_and_printed(tmp_path: Path, capsys) -> None:
    """Consumer: the power user who reads the printed recipe (``-v``) and trusts the
    receipt to describe it. Failure: ``train`` runs something other than the
    file it wrote and the text it printed: another dataset than the shipped
    example ``example:`` names, or a learning rate or LoRA rank other than the
    printed default (a LoRA run at a full-fine-tuning rate, or the reverse)."""
    out = tmp_path / "run"
    code = main(
        [
            "train",
            "--model", MODEL,
            "--data", "example:tiny-sft",
            "--goal", "auto",
            "--steps", "5",
            "--out", str(out),
            "-v",
        ]
    )
    recipe = out / "recipe.yaml"
    printed = capsys.readouterr().out
    assert recipe.read_text() in printed
    receipt = read_receipt(out)
    assert code == (EXIT_BLOCKED if receipt["ship_gate"]["blocks_export"] else EXIT_OK)
    shipped = resources.files("actuator.examples") / "tiny-sft.jsonl"
    split = json.loads((out / "data" / "split.json").read_text())
    assert split["source"]["path"] == str(Path(str(shipped)).resolve())
    # It trains on the training split alone, never the held-out rows.
    dataset = Path(load_recipe(recipe).transform.dataset)
    assert dataset == (out / "data" / "train.jsonl").resolve()
    assert len(dataset.read_text().splitlines()) == len(split["train"])
    # Each printed default against the value the trainer read back (receipt `training`).
    chosen = dict(re.findall(r"#\s+(\S+)=(\S+): default chosen because", printed))
    assert float(chosen["training.learning_rate"]) == receipt["training"]["learning_rate"]
    assert int(chosen["lora.r"]) == receipt["training"]["lora"]["r"]
    # The receipt pins the run's recipe by its path and the digest of its
    # compiled form; both must be the file on disk, recompiled independently.
    assert receipt["run"]["source"] == str(recipe)
    assert receipt["provenance"]["config_sha256"] == config_digest(
        compile_recipe(load_recipe(recipe)).config
    )
    # Steps run, as every engine reads them back: on the mlx engine `train` writes
    # `guardrails: []`, so the run has no contract.
    assert receipt["training"]["steps"] == 5


def test_the_presets_write_their_levers_only_where_the_levers_can_run(
    tmp_path: Path, monkeypatch
) -> None:
    """Consumer: the user who types --fast or --low-memory and reads the recipe.
    Failure: a preset missing a lever it promises, or writing Liger or padding-free batching
    where it cannot run (a run that refuses after the split and the recipe were written), or
    losing the other levers with it; no length (the fixture's 64 tokens without padding-free
    batching; with it, no bound and no memory estimate): on the actuator engine, which train
    writes on an NVIDIA GPU, every row is truncated to the length. The machine is stubbed (one
    24 GiB NVIDIA GPU, ``hardware.detect``), and so is what can run on it. ``--dry-run``: each
    composition is read off the document, and only the split is written, where the recipe names
    it."""
    from actuator.cli._main import build_parser
    from actuator.recipes import hardware
    from actuator.recipes.train import compile_train

    monkeypatch.setattr(hardware, "detect", lambda: hardware.Machine("cuda", (24.0,)))

    def training(flag: str, liger_cannot: str | None, flash_cannot: str | None = None) -> dict:
        # DATA positionally (`actuator train DATA`): the value `_cmd_train` hands compile_train.
        argv = ["train", "example:tiny-sft", "--model", MODEL, "--out", str(tmp_path),
                "--dry-run", flag]
        args = build_parser().parse_args(argv)
        levers = lambda *, liger, bitsandbytes, model, padding_free, engine: liger_cannot if liger else flash_cannot if padding_free else None
        document = compile_train(
            args, mps_available=lambda: False, cuda_levers_unavailable=levers,
            vllm_unavailable=lambda: None,
        )[0]
        return {**document["training"], "quantization": document.get("quantization")}

    fast = training("--fast", None)
    assert (fast["use_liger_kernel"], fast["padding_free"]) == (True, True) and "max_length" in fast
    no_flash = training("--fast", None, "FlashAttention cannot be loaded here")
    assert "padding_free" not in no_flash and no_flash["use_liger_kernel"] is True and "max_length" in no_flash
    low = {"optim": "paged_adamw_8bit", "quantization": "nf4"}
    assert {k: training("--low-memory", None)[k] for k in low} == low
    assert training("--low-memory", None)["use_liger_kernel"] is True
    no_liger = training("--fast", "no kernels for 'gpt2'")
    assert "use_liger_kernel" not in no_liger and no_liger["padding_free"] is True
    dropped = training("--low-memory", "no kernels for 'gpt2'")
    assert "use_liger_kernel" not in dropped and {k: dropped[k] for k in low} == low


def test_train_refuses_a_used_out_and_a_missing_model_before_anything_is_written(
    tmp_path: Path,
) -> None:
    """Consumer: the user at the terminal. Two inputs the seam refuses before writing:
    an ``--out`` holding a prior run's record (failure: a foreign ``recipe.yaml`` left
    beside that record) and a missing path-shaped ``--model`` (failure: an exit-3 crash
    at the reference stage, while loading the model)."""
    sft = str(ROOT / "examples" / "data" / "tiny-sft.jsonl")
    out = tmp_path / "run"
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "receipt.json").write_text("{}")
    code = main(["train", "--model", MODEL, "--data", sft, "--out", str(prior)])
    assert code == EXIT_REFUSED and not (prior / "recipe.yaml").exists()
    missing = str(tmp_path / "no-such-model")
    code = main(["train", "--model", missing, "--data", sft, "--out", str(out)])
    assert code == EXIT_REFUSED and not out.exists()
