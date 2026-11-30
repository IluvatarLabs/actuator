"""``actuator run`` end to end, on two shipped recipes. Marked ``trl``.

These are the hand-written recipes ``examples/README.md`` and ``docs/usage.md`` point a
power user at, so what is asserted is what that user sees: the flow runs, the receipt is
written, and every claim on it is one the run can support.
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import pytest

from actuator.audit.receipt import read_receipt
from actuator.cli import main

pytestmark = pytest.mark.trl

ROOT = Path(__file__).resolve().parents[2]


def run(name: str, out: Path, *, new_run_id: str | None = None) -> int:
    argv = ["run", str(ROOT / "recipes" / "examples" / f"{name}.yaml"), "--out", str(out)]
    if new_run_id is not None:
        argv += ["--new-run-id", new_run_id]
    return main(argv)


@pytest.fixture(scope="module")
def guard_sft_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("guard-sft")
    assert run("guard-sft", out) == 0
    return out


@pytest.fixture(scope="module")
def anchored_dpo_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("anchored-dpo")
    with pytest.MonkeyPatch.context() as patch:  # the run's $TMPDIR, read by a test below
        patch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("tmp", numbered=False)))
        assert run("anchored-dpo", out) == 0
    return out


# ---------------------------------------------------------------------------
# guard-sft
# ---------------------------------------------------------------------------


def test_the_run_reached_its_budget(guard_sft_run: Path) -> None:
    contract = read_receipt(guard_sft_run)["contract"]
    assert contract["steps"] == contract["budget"] == 20
    assert contract["status"] == "completed"


def test_the_untouched_and_the_trained_model_are_scored_on_the_training_device(
    tmp_path: Path, monkeypatch
) -> None:
    """Consumer: every Apple Silicon user training on MPS. Failure: a no-regression
    verdict comparing the untouched model scored on the CPU (or in the checkpoint's
    bf16) with the trained one on MPS in float32."""
    import json

    import torch
    import yaml

    if not torch.backends.mps.is_available():
        pytest.skip("needs Apple's MPS")
    monkeypatch.chdir(ROOT)
    document = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    document["sft"] = {"device": "mps", "dtype": "float32"}
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(document))
    # 0 or 2 (the gate blocked): the verdict is the fixture's; the numerics are the subject.
    assert main(["run", str(tmp_path / "r.yaml"), "--out", str(tmp_path / "out")]) in (0, 2)
    reference = json.loads(next((tmp_path / "out").glob("reference-*.json")).read_text())
    training = read_receipt(tmp_path / "out")["training"]
    assert reference["device"] == training["device"] == "mps"
    assert reference["dtype"] == training["precision"]["dtype"] == "float32"


@pytest.mark.parametrize("case", ["fp32-profile", "lora"])
def test_the_exported_artifact_reloaded_reproduces_the_scored_completions(
    case: str, tmp_path: Path, monkeypatch
) -> None:
    """Consumer: anyone reloading the artifact (``actuator eval``, ``chat``, a server).
    Failure: a gate verdict about other bytes or other numerics than the artifact's: the
    promoted ``export-native`` not being the bytes the final measurement scored (a rename
    or staging bug), or the scoring dtype not applied at load at both ends (a declared
    evaluation profile's dtype applied when the untouched model is scored, where it differs
    from the checkpoint's own (the fp32 profile beside a bf16 checkpoint; the final
    measurement's end is tests/eval/test_cli.py's bf16-profile case); a LoRA run's merged
    export). The reload
    is the appliance's own scorer at the numerics the reference file read off the
    untouched model. (Both cases' preserve entry is no gate invariant, so the run exports
    whatever the verdict would have been: the subject is the reload, not the fixture's
    verdict.)"""
    import json
    from importlib.metadata import version

    import yaml

    from actuator.adapters.trl.appliance import generate_all
    from actuator.eval.runtime import RuntimeProfile
    from actuator.probes import load_pack

    monkeypatch.chdir(ROOT)
    recipe = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    profile = {"engine_version": version("transformers"), "device": "cpu", "dtype": "float32",
               "max_new_tokens": 24, "apply_chat_template": False}
    preserve = [{"probe": "format-invariants", "setpoint": "within 25% of reference"}]
    declared = ({"evaluation": profile, "preserve": preserve} if case == "fp32-profile"
                else {"lora": {}, "preserve": preserve})
    (tmp_path / "r.yaml").write_text(yaml.safe_dump({**recipe, **declared}))
    assert main(["run", str(tmp_path / "r.yaml"), "--out", str(tmp_path / "out")]) == 0
    reference = json.loads(next((tmp_path / "out").glob("reference-*.json")).read_text())
    again, _ = generate_all(
        read_receipt(tmp_path / "out")["export"]["path"],
        {"format-invariants": load_pack("format-invariants")}, seed=0,
        device=reference["device"], dtype=reference["dtype"],
        profile=RuntimeProfile(**profile) if "evaluation" in declared else None,
    )
    final = json.loads((tmp_path / "out" / "final-completions.json").read_text())
    assert again["format-invariants"] == final["format-invariants"]


def test_probe_scores_at_the_cadence_change_nothing(
    guard_sft_run: Path, tmp_path: Path, monkeypatch
) -> None:
    """Consumer: the search driver, which prunes trials on these rows.
    Failure: rows written at another cadence than declared, or scoring that changes the
    run it observes (its gate or its export)."""
    import json

    import yaml

    monkeypatch.chdir(ROOT)
    items = [0, 3, 7, 12, 40, 63]
    recipe = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    recipe["probe_scores"] = {"cadence": "5step", "items": {"format-invariants": items}}
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(recipe))
    assert main(["run", str(tmp_path / "r.yaml"), "--out", str(tmp_path / "out")]) == 0
    lines = (tmp_path / "out" / "probe-scores.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [(r["step"], r["probe"], r["items"]) for r in rows] == [
        (step, "format-invariants", items) for step in (5, 10, 15, 20)
    ]
    scored, unscored = read_receipt(tmp_path / "out"), read_receipt(guard_sft_run)
    assert scored["ship_gate"] == unscored["ship_gate"]
    assert scored["export"]["digest"] == unscored["export"]["digest"]


def test_with_control_omitted_the_native_recipe_trains_and_is_gated(
    guard_sft_run: Path, tmp_path: Path, monkeypatch
) -> None:
    """Consumer: a user who wants the native recipe and a receipt, no
    controller. Failure: the omitted case refused, or a control system nobody declared.
    guard-sft's one guardrail never fires here: it is the dormant-control twin."""
    import yaml

    monkeypatch.chdir(ROOT)
    recipe = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    (tmp_path / "r.yaml").write_text(yaml.safe_dump({**recipe, "guardrails": []}))
    assert main(["run", str(tmp_path / "r.yaml"), "--out", str(tmp_path / "out")]) == 0
    omitted, dormant = read_receipt(tmp_path / "out"), read_receipt(guard_sft_run)
    assert omitted["control"] == "omitted" and omitted["contract"] is None
    assert not (tmp_path / "out" / "audit.jsonl").exists()
    assert omitted["ship_gate"] == dormant["ship_gate"]
    assert omitted["export"]["digest"] == dormant["export"]["digest"]


def test_distillation_with_control_omitted_trains_at_its_fixed_weight(
    tmp_path: Path, monkeypatch
) -> None:
    """Consumer: a user distilling with no controller. Failure: the run refused, or
    one at weight 0 (an SFT run with a distillation label). The guard-mode twin holds
    ``distill.weight`` at its lower bound, 0.25, which is the fixed weight here."""
    import yaml

    monkeypatch.chdir(ROOT)
    base = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    distill = {**base["transform"], "kind": "distill", "teacher_model": base["model"]}
    base = {**base, "transform": {**distill, "temperature": 2.0}}
    kl = {"probe": "gsm8k-mini", "setpoint": {"kind": "absolute", "value": 0.1}, "sensor": "probe.kl"}
    loop = {"mode": "guard", "knob": "distill.weight", "bounds": [0.25, 2.0],
            "gains": {"k_p": 1.0, "k_i": 0.1}}
    runs = {
        "omitted": {**base, "guardrails": [], "training": {"distill_weight": 0.25}},
        "dormant": {**base, "preserve": [kl, *base["preserve"]], "controllers": {"tf": loop}},
    }
    for name, document in runs.items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(document))
        assert main(["run", str(tmp_path / f"{name}.yaml"), "--out", str(tmp_path / name)]) == 0
    omitted, dormant = read_receipt(tmp_path / "omitted"), read_receipt(tmp_path / "dormant")
    assert omitted["control"] == "omitted" and omitted["ship_gate"] == dormant["ship_gate"]
    assert omitted["export"]["digest"] == dormant["export"]["digest"]


def test_guardrail_only_dpo_trains_and_sft_on_preference_rows_is_refused_unpaid(
    tmp_path: Path, monkeypatch
) -> None:
    """Consumer: a user running ``actuator run``. Failure: a defect exit (3),
    after the model load and the reference measurement, for an operator input. DPO with
    only a guardrail trains on TRL's own DPOTrainer; SFT on preference pairs is refused
    before anything is measured."""
    import yaml

    monkeypatch.chdir(ROOT)
    base = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    pairs = {**base["transform"], "dataset": "examples/data/tiny-dpo.jsonl"}
    for name, kind in (("dpo", "dpo"), ("sft", "sft")):
        document = {**base, "transform": {**pairs, "kind": kind}, "budget": {"steps": 4}}
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(document))
    assert main(["run", str(tmp_path / "dpo.yaml"), "--out", str(tmp_path / "dpo")]) == 0
    receipt = read_receipt(tmp_path / "dpo")
    assert receipt["contract"]["status"] == "completed" and receipt["ship_gate"]["checks"]
    assert main(["run", str(tmp_path / "sft.yaml"), "--out", str(tmp_path / "sft")]) == 2
    assert not (tmp_path / "sft").exists()


def test_each_memory_and_speed_toggle_reaches_its_component_and_reads_back(
    tmp_path: Path, monkeypatch
) -> None:
    """Consumer: the receipt's reader. Failure: a toggle declared that never reaches
    its component (the 4-bit base, Liger, padding-free FlashAttention, activation
    offloading, the paged 8-bit AdamW), or one that stays on when switched off; padding-free
    without packing off TRL's route (``max_length=None``) or its null length on a run without
    it; and a QLoRA run exporting a 4-bit model, not its adapter merged into the base. CUDA.
    Each run is its own process, as ``actuator run`` is: Liger patches transformers'
    model classes for the whole process (liger-kernel ``monkey_patch.py:1783-1799``)."""
    import json
    import subprocess
    import sys

    import torch
    import yaml

    from actuator.adapters.trl.appliance import PADDING_FREE_ATTENTION
    from actuator.recipes.schema import APPLIANCE_MAX_LENGTH

    if not torch.cuda.is_available():
        pytest.skip("the toggles' components run on CUDA")
    for extra in ("liger_kernel", "bitsandbytes", "kernels"):  # the cuda extra
        pytest.importorskip(extra)
    monkeypatch.chdir(ROOT)
    off = yaml.safe_load((ROOT / "recipes/examples/guard-sft.yaml").read_text())
    off.update(guardrails=[], lora={}, budget={"steps": 4},
               preserve=[{"probe": "format-invariants", "setpoint": "within 25% of reference"}])
    toggles = {"use_liger_kernel": True, "padding_free": True,
               "activation_offloading": True, "optim": "paged_adamw_8bit"}
    for name, document in (("on", {**off, "quantization": "nf4", "training": toggles}),
                           ("off", off)):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(document))
        command = ["run", str(tmp_path / f"{name}.yaml"), "--out", str(tmp_path / name)]
        subprocess.run([sys.executable, "-m", "actuator.cli", *command], check=True)
    on, off = (read_receipt(tmp_path / name)["training"] for name in ("on", "off"))
    assert on["quantization"]["bnb_4bit_quant_type"] == "nf4" and off["quantization"] is None
    assert (on["optim"], on["optimizer_class"]) == ("paged_adamw_8bit", "bitsandbytes.optim.adamw.AdamW")
    assert off["optimizer_class"] == "torch.optim.adamw.AdamW"
    assert on["attn_implementation"] == PADDING_FREE_ATTENTION != off["attn_implementation"]
    assert (on["padding_free"], on["packing"], on["max_length"]) == (True, False, None)
    assert (off["padding_free"], off["packing"], off["max_length"]) == (False, False, APPLIANCE_MAX_LENGTH)
    for key in ("use_liger_kernel", "activation_offloading"):
        assert (on[key], off[key]) == (True, False), key
    export = Path(read_receipt(tmp_path / "on")["export"]["path"])
    assert "quantization_config" not in json.loads((export / "config.json").read_text())


# ---------------------------------------------------------------------------
# anchored-dpo — the steering loop
# ---------------------------------------------------------------------------


def test_no_trainer_scratch_directory_outlives_the_run(
    anchored_dpo_run: Path, tmp_path_factory
) -> None:
    """Consumer: every user. Failure: an empty ``actuator-<run.id>-*``
    directory left in ``$TMPDIR`` by each trainer a run builds (WARM and the steered
    run here)."""
    gc.collect()
    assert not list((tmp_path_factory.getbasetemp() / "tmp").glob("actuator-*"))


def test_the_anchor_controller_ran_the_full_pipeline_in_guard(anchored_dpo_run: Path) -> None:
    """`guard` runs everything and writes nothing: the counterfactual is recorded."""
    contract = read_receipt(anchored_dpo_run)["contract"]
    anchor = next(c for c in contract["controllers"] if c["id"] == "anchor")
    assert anchor["mode"] == "guard"
    assert contract["shadow_writes"].get("anchor", 0) > 0
    assert not contract["applied_writes"]


def test_the_setpoint_resolved_to_a_measured_pv_value(anchored_dpo_run: Path) -> None:
    """Not zero, and not the probe-score fraction: the PV's own measured range."""
    document = read_receipt(anchored_dpo_run)
    calibration = document["calibration"]
    assert calibration["resolved"], calibration["note"]
    target = calibration["resolved"]["anchor"]["value"]
    assert target > 0.0
    pv_range = calibration["pv_range"]["gsm8k-mini"]
    assert pv_range["hi"] > pv_range["lo"]
    assert target == pytest.approx(pv_range["hi"] * 1.03)
    # And the probe score is on the receipt too, as a *different* number.
    assert calibration["probe_scores"]["gsm8k-mini"] != target


# ---------------------------------------------------------------------------
# the claims on the receipt
# ---------------------------------------------------------------------------


def test_a_probe_the_fixture_cannot_score_is_never_reported_as_preserved(
    anchored_dpo_run: Path,
) -> None:
    """The measurement, not the hope. ``gsm8k-mini`` scores 0/64 on the recipe's model,
    ``trl-internal-testing/tiny-Qwen2ForCausalLM-2.5``."""
    preserved = {p["probe"]: p for p in read_receipt(anchored_dpo_run)["preserved"]}
    assert preserved["gsm8k-mini"]["met"] is None
    assert "cannot be a reference" in preserved["gsm8k-mini"]["reason"]


def test_the_completed_trained_model_has_a_hashed_backend_native_export(
    anchored_dpo_run: Path,
) -> None:
    from transformers import AutoTokenizer

    from actuator.recipes.schema import hub_source

    document = read_receipt(anchored_dpo_run)
    export = document["export"]
    assert export["performed"] is True
    assert export["formats"] == ["backend-native"]
    assert export["digest"].startswith("sha256:")
    exported = Path(export["path"])
    assert exported.is_dir()
    assert export["files"]
    # A consumer of the artifact gets the run's tokenizer from it, not an empty one
    # (transformers builds a 1-token tokenizer from a directory holding none).
    repo, revision = hub_source(document["run"]["model"])
    base = AutoTokenizer.from_pretrained(repo, revision=revision)
    assert AutoTokenizer.from_pretrained(exported).get_vocab() == base.get_vocab()


def test_a_tampered_artifact_is_caught_by_explain(guard_sft_run: Path, capsys) -> None:
    """The control: the bundles above must be able to fail."""
    audit = guard_sft_run / "audit.jsonl"
    original = audit.read_bytes()
    try:
        audit.write_bytes(original + b'{"injected": true}\n')
        main(["explain", str(guard_sft_run)])
        out = capsys.readouterr().out
        assert "EVIDENCE INTEGRITY" in out
        assert "audit.jsonl" in out
    finally:
        audit.write_bytes(original)


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------


def test_a_second_run_into_one_directory_is_refused_rather_than_overwriting_it(
    tmp_path,
) -> None:
    """The append-only audit log, whose history is never rewritten.

    Without the refusal, running ``guard-sft`` twice into one directory leaves one
    ``audit.jsonl`` with a different sha256 and no way back to the first — no
    prompt, no backup, no warning.
    """
    assert run("guard-sft", tmp_path) == 0
    before = (tmp_path / "audit.jsonl").read_bytes()
    assert run("guard-sft", tmp_path) == 2
    assert (tmp_path / "audit.jsonl").read_bytes() == before


# ---------------------------------------------------------------------------
# Presets, driven through `actuator run`
# ---------------------------------------------------------------------------


def _preset_recipe(tmp_path: Path, presets: list[str], *, kind: str, **transform) -> Path:
    import yaml

    preserve: list[dict] = [{"probe": "format-invariants", "setpoint": "no-regression"}]
    controllers: dict = {}
    if kind == "dpo":
        preserve.insert(
            0,
            {
                "probe": "gsm8k-mini",
                "setpoint": "within 3% of baseline",
                "sensor": "probe.drift/mse",
            },
        )
        controllers = {
            "anchor": {
                "law": "pi",
                "mode": "guard",
                "bounds": [0.0, 2.0],
                "gains": {"k_p": 40.0, "k_i": 2.0},
            }
        }
    document = {
        "run": {"id": "-".join(presets)[:24], "seed": 0},
        "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
        "transform": {
            "kind": kind,
            "dataset": f"examples/data/tiny-{kind}.jsonl",
            "backend": "trl",
            **transform,
        },
        # 30 steps, not 4: `stability/grad_zscore` is armed by a GradNormTracker
        # whose warm-up is 25 raw norms (ZClip's stated default), and the WARM
        # window needs at least two usable samples after the step-0 transient is
        # dropped. A budget below either threshold makes a preset look inert when
        # what actually happened is that its sensor never armed.
        "budget": {"steps": 30},
        "preserve": preserve,
        "controllers": controllers,
        "guardrails": presets,
        "compute": "local",
        "report": str(tmp_path / "out"),
    }
    path = tmp_path / "preset.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_cost_ceiling_halts_a_real_run_at_its_declared_fraction(
    tmp_path, monkeypatch
) -> None:
    """A constructed breach, end to end, on the shipped producer.

    The producer emits ``step / total`` on a 0-based step — supremum
    ``(total-1)/total`` — so a ``threshold: 1.0`` could not fire on a run of any
    length, while appearing on the receipt as a bound guardrail. Here the preset
    stops a 30-step run at 90% of its StepBudget.
    """
    monkeypatch.chdir(ROOT)
    recipe = _preset_recipe(tmp_path, ["cost_ceiling"], kind="sft")
    assert main(["run", str(recipe)]) in (0, 2)
    contract = read_receipt(tmp_path / "out")["contract"]
    assert contract["status"] == "halted"
    assert contract["verbs"].get("halt"), "the ceiling did not fire"
    # Late in the budget, and before it: a ceiling that fires on step 0 permits
    # nothing, and one that fires only at the end restates the budget.
    assert 0 < contract["halted_at"] < contract["budget"] - 1
    intervention = read_receipt(tmp_path / "out")["interventions"][0]
    assert intervention["controller"] == "cost_ceiling"
    assert intervention["honoured"] is True


def test_the_dpo_runnable_presets_run_end_to_end(tmp_path, monkeypatch) -> None:
    """``entropy_floor`` on a real run.

    It adopts the declared anchor loop as its override-selector child (it relaxes
    anchoring on mode collapse), and ``policy/entropy`` comes off the
    anchor's own probe forward. ``envelope_breach`` is not here: it is
    refused at compile, because the only band this build can produce halts a
    healthy run.
    """
    monkeypatch.chdir(ROOT)
    recipe = _preset_recipe(tmp_path, ["entropy_floor"], kind="dpo")
    assert main(["run", str(recipe)]) in (0, 2)
    document = read_receipt(tmp_path / "out")
    contract = document["contract"]
    assert contract["preflight"] == "pass"
    assert contract["status"] == "completed", contract.get("halted_at")
    bound = {c["id"] for c in contract["controllers"]}
    assert "entropy_floor" in bound
    assert contract["signal_readings"]["policy/entropy"] > 0
    # The selector owns the knob and the declared loop is inside it.
    assert list(contract["knobs"]) == ["anchor.lambda"]
