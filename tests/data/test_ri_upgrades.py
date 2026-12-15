"""Targeted invariant tests for Research Intelligence data-stack upgrades.

Covers:
1. Group-stratified splitting (--group-by): zero cross-split leakage, union-find across
   group_by + exact content, whitespace normalization, and loud refusal on None/blank/NaN.
2. Encrypted reasoning-block detection & stripping (arXiv:2608.09867), trace import
   default stripping, quality_report surfacing, and Hub push privacy refusal gate.
3. HF 3-check RL verifier gate (ref >= 1.0, empty <= 0.0, known_wrong <= 0.0) and
   Verbalized Sampling on ColumnSpec.
4. In-memory-verified chat-template baking (Llama strftime_now, Gemma raise_exception,
   list-form "default" entry, untouched disk + no .bak on invalid Jinja, pre-distill validation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from actuator.actuators.hub import push_dataset_to_hub
from actuator.data.cli import add_arguments
from actuator.data.cli import run as run_data_cli
from actuator.data.concept import build_concept_dataset, preview_concept_dataset
from actuator.data.distill_prompt import (
    BAKED_END_MARKER,
    BAKED_START_MARKER,
    bake_system_prompt_into_chat_template,
    validate_bake_target,
)
from actuator.data.quality import (
    detect_encrypted_reasoning_blocks,
    quality_report,
    strip_encrypted_reasoning_blocks,
)
from actuator.data.rows import DataRefusal, split, validate, write_split
from actuator.data.traces import convert_traces, import_traces
from actuator.errors import ActuatorRefusal
from actuator.recipes.data import ColumnSpec, ConceptDataSpec


# ---------------------------------------------------------------------------
# 1. Group-stratified splitting (--group-by)
# ---------------------------------------------------------------------------


def test_group_by_split_zero_leakage_and_whitespace_normalization(tmp_path: Path) -> None:
    rows = []
    for g_idx in range(10):
        # Mix whitespace-padded group IDs for the same logical patient
        raw_gid = f" patient_{g_idx} " if g_idx % 2 == 0 else f"patient_{g_idx}"
        rows.append(
            {
                "prompt": f"Patient {g_idx} scan alpha",
                "completion": f"Observation alpha for {g_idx}",
                "patient_id": raw_gid,
            }
        )
        rows.append(
            {
                "prompt": f"Patient {g_idx} scan beta",
                "completion": f"Observation beta for {g_idx}",
                "patient_id": f"patient_{g_idx}",
            }
        )
    # Exact content duplicate shared across patient_0 and patient_1 must union-find into one split
    rows.append(
        {
            "prompt": "Patient 0 scan alpha",
            "completion": "Observation alpha for 0",
            "patient_id": "patient_1",
        }
    )

    data_file = tmp_path / "patients.jsonl"
    data_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    validated = validate(data_file, check_quality=False)
    parts = split(
        validated.rows,
        shape=validated.shape,
        seed=42,
        dev=0.2,
        unseen=0.2,
        group_by="patient_id",
    )

    split_groups = {
        name: {validated.rows[i]["patient_id"].strip() for i in indices}
        for name, indices in parts.items()
    }
    assert split_groups["train"].isdisjoint(split_groups["dev"])
    assert split_groups["train"].isdisjoint(split_groups["unseen"])
    assert split_groups["dev"].isdisjoint(split_groups["unseen"])
    # patient_0 and patient_1 shared an exact content copy, so they must land in the same split
    p0_split = next(name for name, gs in split_groups.items() if "patient_0" in gs)
    p1_split = next(name for name, gs in split_groups.items() if "patient_1" in gs)
    assert p0_split == p1_split

    out_dir = tmp_path / "split_out"
    record = write_split(
        validated,
        parts,
        out_dir,
        source=str(data_file),
        seed=42,
        fractions={"dev": 0.2, "unseen": 0.2},
        group_by="patient_id",
    )
    assert record["group_by"] == "patient_id"
    assert sum(record["group_counts"].values()) == 10
    disk_record = json.loads((out_dir / "split.json").read_text(encoding="utf-8"))
    assert disk_record["group_by"] == "patient_id"
    assert disk_record["group_counts"] == record["group_counts"]

    q = quality_report(validated.rows, group_by="patient_id")
    assert q["group_by"] == "patient_id"
    assert q["group_counts"]["patient_0"] == 2
    assert q["group_counts"]["patient_1"] == 3
    assert q["group_distribution"]["unique_groups"] == 10
    assert q["group_distribution"]["missing_rows"] == 0
    assert q["ok"] is True


@pytest.mark.parametrize("bad_val", [None, "", "   \t\n", float("nan")])
def test_group_by_split_refuses_missing_whitespace_and_nan(bad_val: object) -> None:
    rows = [
        {"prompt": f"q{i}", "completion": f"a{i}", "study_id": f"study_{i}"}
        for i in range(6)
    ]
    rows[2]["study_id"] = bad_val
    with pytest.raises(DataRefusal, match="--group-by 'study_id'"):
        split(rows, shape="prompt-completion", seed=0, dev=0.2, unseen=0.2, group_by="study_id")


def test_group_by_split_refuses_missing_column() -> None:
    rows = [{"prompt": f"q{i}", "completion": f"a{i}"} for i in range(6)]
    with pytest.raises(DataRefusal, match="column not found"):
        split(rows, shape="prompt-completion", seed=0, dev=0.2, unseen=0.2, group_by="patient_id")


# ---------------------------------------------------------------------------
# 2. Encrypted reasoning-block detection, stripping, traces, and Hub refusal
# ---------------------------------------------------------------------------


def test_encrypted_reasoning_detect_and_strip_comprehensive() -> None:
    payload = {
        "messages": [
            {"role": "user", "content": "Help me debug"},
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "opaque_blob_123"},
                    {
                        "type": "thinking",
                        "thinking": "internal thought",
                        "signature": "EqoBCkYIAxgCIkBopaqueSignatureValue1234567890",
                    },
                    {"type": "text", "text": "Here is <redacted_thinking>secret</redacted_thinking> the answer."},
                ],
                "thoughtSignature": "gemini_sig_abc",
                "encrypted_content": "openai_enc_xyz",
            },
        ],
        "meta": (
            {"thought_signature": "sig_in_tuple", "reasoning_signature": "rsig_1"},
            {"<redacted_thinking>k</redacted_thinking>note": "ok"},
        ),
    }
    findings = detect_encrypted_reasoning_blocks(payload)
    assert len(findings) >= 6

    cleaned, count = strip_encrypted_reasoning_blocks(payload)
    assert count >= 6
    assert detect_encrypted_reasoning_blocks(cleaned) == []
    # Original input must not be mutated
    assert len(detect_encrypted_reasoning_blocks(payload)) >= 6
    assert cleaned["messages"][1]["content"][-1]["text"] == "Here is  the answer."
    assert isinstance(cleaned["meta"], tuple)

    q = quality_report([payload])
    assert q["encrypted_reasoning"]["total_blocks"] >= 6
    assert q["pii"]["encrypted_reasoning_blocks"] >= 6
    assert q["ok"] is False


def test_traces_strip_encrypted_reasoning_by_default(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    rec = {
        "passed": True,
        "messages": [
            {"role": "user", "content": "Fix the test"},
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "secret_blob_999"},
                    {"type": "text", "text": "Done <redacted_thinking>hidden</redacted_thinking> now."},
                ],
                "encrypted_content": "enc_payload",
            },
        ],
    }
    trace_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    out_stripped = tmp_path / "clean.jsonl"
    summary = import_traces(trace_file, out_stripped)
    assert summary["kept"] == 1
    assert summary["encrypted_reasoning_blocks_stripped"] >= 3
    written = json.loads(out_stripped.read_text(encoding="utf-8").strip())
    assert detect_encrypted_reasoning_blocks(written) == []
    assert written["provenance"]["encrypted_reasoning_stripped"] is True

    _, summary_unstripped = convert_traces([rec], strip_reasoning_blobs=False)
    assert summary_unstripped["encrypted_reasoning_blocks_stripped"] == 0
    assert summary_unstripped["encrypted_reasoning_blocks_detected"] >= 3


def test_hub_push_refuses_pii_and_encrypted_reasoning_blocks(tmp_path: Path) -> None:
    pii_file = tmp_path / "pii.jsonl"
    pii_file.write_text(
        json.dumps({"prompt": "Email alice@example.com", "completion": "Sent."}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="PII/secret"):
        push_dataset_to_hub(pii_file, "org/test-ds", dry_run=True)

    # Explicit opt-in succeeds on dry-run
    res = push_dataset_to_hub(pii_file, "org/test-ds", dry_run=True, allow_pii=True)
    assert res["dry_run"] is True
    assert res["allow_pii"] is True

    enc_file = tmp_path / "enc.jsonl"
    enc_file.write_text(
        json.dumps(
            {
                "prompt": "Explain photosynthesis",
                "completion": "Plants convert light.",
                "thoughtSignature": "opaque_sig_9876543210",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal, match="encrypted reasoning block"):
        push_dataset_to_hub(enc_file, "org/test-enc", dry_run=True)


# ---------------------------------------------------------------------------
# 3. HF 3-check RL verifier gate + Verbalized Sampling
# ---------------------------------------------------------------------------


def test_concept_rl_3check_rejects_false_positive_verifier(tmp_path: Path) -> None:
    spec = ConceptDataSpec(
        name="rl-gate-test",
        concept="simple addition",
        method="grpo",
        provider="ollama/qwen3:8b",
        count=2,
        heldout_count=1,
        seed=7,
    )

    idx_counter = {"n": 0}

    def fake_complete(prompt: str, system_prompt: str | None = None, *, column: str, **_: object) -> str:
        if column == "prompt":
            idx_counter["n"] += 1
            return f"Compute {idx_counter['n']} + 1"
        return str(idx_counter["n"] + 1)

    # False-positive verifier: scores 1.0 on ref, 0.0 on empty, BUT 1.0 on any non-empty wrong answer!
    def buggy_verifier(candidate: str, reference: str) -> float:
        return 1.0 if candidate.strip() else 0.0

    preview = preview_concept_dataset(
        spec, preview_count=2, complete_fn=fake_complete, verify_fn=buggy_verifier
    )
    assert preview["generated"] == 0
    assert preview["known_wrong_rejected"] == 2
    assert preview["rl_sanity_dropped"] == 2

    # Sound verifier: scores 1.0 ONLY on exact match with reference
    def sound_verifier(candidate: str, reference: str) -> float:
        return 1.0 if candidate.strip() == reference.strip() else 0.0

    manifest = build_concept_dataset(
        spec, tmp_path / "built_rl", complete_fn=fake_complete, verify_fn=sound_verifier
    )
    assert manifest["heldout_rows"] == 1
    assert manifest["train_rows"] == 2
    assert manifest["known_wrong_rejected"] == 0
    assert manifest["rl_sanity_kept"] == 3


def test_concept_verbalized_sampling_wraps_and_samples() -> None:
    seen_prompts: list[str] = []
    spec = ConceptDataSpec(
        name="vs-test",
        concept="creative biology questions",
        method="sft",
        provider="ollama/qwen3:8b",
        count=2,
        heldout_count=0,
        seed=11,
        columns=(
            ColumnSpec(
                name="prompt",
                kind="prompt",
                template="Write a question about {concept}.",
                verbalized_sampling=True,
                verbalized_k=3,
            ),
            ColumnSpec(
                name="completion",
                kind="completion",
                template="Answer: {prompt}",
            ),
        ),
    )

    def fake_complete(prompt: str, system_prompt: str | None = None, *, column: str, **_: object) -> str:
        seen_prompts.append(prompt)
        if column == "prompt":
            return (
                '<candidate prob="0.5">How does ATP synthase rotate?</candidate>\n'
                '<candidate prob="0.3">Why do extremophiles stabilize membranes?</candidate>\n'
                '<candidate prob="0.2">How do riboswitches regulate translation?</candidate>'
            )
        return "Concise grounded answer."

    preview = preview_concept_dataset(spec, preview_count=1, complete_fn=fake_complete)
    assert preview["generated"] == 1
    assert any("<candidate prob=" in p for p in seen_prompts)
    chosen_prompt = preview["rows"][0]["prompt"][0]["content"]
    assert chosen_prompt in {
        "How does ATP synthase rotate?",
        "Why do extremophiles stabilize membranes?",
        "How do riboswitches regulate translation?",
    }
    assert preview["rows"][0]["provenance"]["verbalized_sampling_candidates"]["prompt"] == 3


# ---------------------------------------------------------------------------
# 4. In-memory-verified chat-template baking
# ---------------------------------------------------------------------------


def test_bake_chat_template_supports_llama_gemma_and_list_default(tmp_path: Path) -> None:
    # Llama strftime_now + Gemma raise_exception + list-form "default" at index 1
    model_dir = tmp_path / "exported_model"
    model_dir.mkdir()
    list_template = [
        {"name": "tool_use", "template": "{{ messages[0]['content'] }}"},
        {
            "name": "default",
            "template": (
                "{%- if not messages -%}{{ raise_exception('empty') }}{%- endif -%}"
                "Date: {{ strftime_now('%Y-%m-%d') }}\n"
                "{%- for m in messages -%}{{ m['role'] }}: {{ m['content'] }}\n{%- endfor -%}"
            ),
        },
    ]
    cfg_path = model_dir / "tokenizer_config.json"
    cfg_path.write_text(json.dumps({"chat_template": list_template}), encoding="utf-8")

    result = bake_system_prompt_into_chat_template(model_dir, "Be brief and exact.")
    assert result["verified"] is True
    assert result["jinja2_roundtrip"] is True
    assert "Be brief and exact." in (result["sample_rendered"] or "")
    assert (model_dir / "tokenizer_config.json.bak").is_file()

    reloaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    # Index 0 ("tool_use") untouched; index 1 ("default") baked
    assert BAKED_START_MARKER not in reloaded["chat_template"][0]["template"]
    assert BAKED_START_MARKER in reloaded["chat_template"][1]["template"]
    assert BAKED_END_MARKER in reloaded["chat_template"][1]["template"]


def test_bake_chat_template_invalid_jinja_leaves_disk_untouched(tmp_path: Path) -> None:
    model_dir = tmp_path / "bad_model"
    model_dir.mkdir()
    cfg_path = model_dir / "tokenizer_config.json"
    original = json.dumps({"chat_template": "{% for m in messages %}{{ m['content'] }}"})
    cfg_path.write_text(original, encoding="utf-8")

    with pytest.raises(ActuatorRefusal, match="was not modified"):
        bake_system_prompt_into_chat_template(model_dir, "Stay concise.")

    assert cfg_path.read_text(encoding="utf-8") == original
    assert not (model_dir / "tokenizer_config.json.bak").exists()


def test_distill_prompt_cli_validates_bake_target_before_distilling(tmp_path: Path) -> None:
    with pytest.raises(ActuatorRefusal, match="Model directory not found"):
        validate_bake_target(tmp_path / "does_not_exist", "Be concise.")

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(json.dumps({"prompt": "Hi"}) + "\n", encoding="utf-8")
    args = parser.parse_args(
        [
            "distill-prompt",
            "--system-prompt",
            "Always answer in one line.",
            "--prompts",
            str(prompts_file),
            "--teacher",
            "openai/gpt-4o-mini",
            "--out",
            str(tmp_path / "out"),
            "--bake-template",
            str(tmp_path / "missing_model_dir"),
            "--residual-prompt",
            "Be brief.",
        ]
    )
    with pytest.raises(ActuatorRefusal, match="Model directory not found"):
        run_data_cli(args)
    assert not (tmp_path / "out").exists()


def test_openai_responses_null_encrypted_content_not_flagged() -> None:
    clean_item = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "ok"}],
        "encrypted_content": None,
    }
    assert detect_encrypted_reasoning_blocks(clean_item) == []
    cleaned, removed = strip_encrypted_reasoning_blocks(clean_item)
    assert removed == 0
    assert cleaned["type"] == "reasoning"


def test_bake_sibling_chat_template_jinja_and_at_prefixed_prompt_file(tmp_path: Path) -> None:
    model_dir = tmp_path / "gemma_export"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    jinja_src = (
        "{% for m in messages %}<start_of_turn>{{ m.role }}\n"
        "{{ m.content }}<end_of_turn>\n{% endfor %}"
    )
    (model_dir / "chat_template.jinja").write_text(jinja_src, encoding="utf-8")

    prompt_file = tmp_path / "residual.txt"
    prompt_file.write_text("@bot: answer in one concise sentence.\n", encoding="utf-8")

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        [
            "distill-prompt",
            "--bake-template",
            str(model_dir),
            "--residual-prompt",
            f"@{prompt_file}",
        ]
    )
    assert run_data_cli(args) == 0
    baked_jinja = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    assert BAKED_START_MARKER in baked_jinja
    assert "@bot: answer in one concise sentence." in baked_jinja
    assert "<start_of_turn>" in baked_jinja
    assert (model_dir / "chat_template.jinja.bak").read_text(encoding="utf-8") == jinja_src
    # tokenizer_config.json stays untouched when sibling chat_template.jinja is used
    assert json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8")) == {}


def test_assay_variant_reward_pipeline_stage1_parses_with_lora() -> None:
    from actuator.recipes.schema import parse_recipe
    from actuator.recipes.sequence import load_pipeline_recipe

    recipe_path = (
        Path(__file__).resolve().parents[2]
        / "recipes"
        / "catalog"
        / "science"
        / "assay-variant-reward.yaml"
    )
    pipe = load_pipeline_recipe(recipe_path)
    stage = pipe.stages[0]
    stage_doc = {
        "run": {"id": "assay-variant-reward-check"},
        "model": pipe.model,
        "quantization": stage.quantization,
        "lora": dict(stage.lora) if isinstance(stage.lora, dict) else stage.lora,
        "budget": {"epochs": stage.epochs},
        "transform": {"kind": stage.method, "dataset": "example:tiny-sft"},
    }
    parsed = parse_recipe(stage_doc)
    assert parsed.transform.kind == "reward"
    assert parsed.lora is not None and parsed.lora.r == 16
