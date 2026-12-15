"""Core unit tests for SKALD, TRSD, Uni-MOPD, SDPO EMA isolation, and MOPD normalization.

All non-tensor tests run cleanly with zero PyTorch or TRL imports (safe on base
installs and macOS). PyTorch tensor tests for TRSD primitives are skipped on
macOS (``darwin``) and run on Linux/GPU test environments.
"""

from __future__ import annotations

import functools
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline import FlowError

# ---------------------------------------------------------------------------
# Zero-torch import purity
# ---------------------------------------------------------------------------


def test_core_modules_import_without_torch() -> None:
    """Importing SKALD, TRSD, self_distill, and distill must not load torch or trl."""
    # Verify inside this process assuming torch has not been imported yet on macOS/base.
    had_torch = "torch" in sys.modules
    import actuator.adapters.trl.distill
    import actuator.adapters.trl.self_distill
    import actuator.adapters.trl.trsd
    import actuator.harness.skald  # noqa: F401

    if not had_torch:
        assert "torch" not in sys.modules
        assert "trl" not in sys.modules


# ---------------------------------------------------------------------------
# SKALD: validation, security gates, answer stripping, and pairing
# ---------------------------------------------------------------------------


def _write_card(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_skald_refuses_missing_and_empty_dirs(tmp_path: Path) -> None:
    from actuator.harness.skald import load_and_validate_skill_cards

    with pytest.raises(ActuatorRefusal) as missing_exc:
        load_and_validate_skill_cards(tmp_path / "does-not-exist")
    assert missing_exc.value.code == "skald_cards_missing"

    empty_dir = tmp_path / "empty_cards"
    empty_dir.mkdir()
    with pytest.raises(ActuatorRefusal) as empty_exc:
        load_and_validate_skill_cards(empty_dir)
    assert empty_exc.value.code == "skald_cards_empty"


def test_skald_refuses_symlink_escape(tmp_path: Path) -> None:
    from actuator.harness.skald import load_and_validate_skill_cards

    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\n\nSecret guidance.\n", encoding="utf-8")
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir()
    (cards_dir / "escape.md").symlink_to(outside)

    with pytest.raises(ActuatorRefusal) as exc:
        load_and_validate_skill_cards(cards_dir)
    assert exc.value.code == "skald_symlink_escape"


def test_skald_enforces_weight_eligible_and_acl_lattice(tmp_path: Path) -> None:
    from actuator.harness.skald import load_and_validate_skill_cards

    # weight_eligible: false must be refused fail-closed.
    ineligible_dir = tmp_path / "ineligible"
    _write_card(
        ineligible_dir / "guide.md",
        "---\n"
        'doc_id: "doc-a"\n'
        'acl_scope: "org:public"\n'
        "weight_eligible: false\n"
        "---\n\n"
        "# Guide\n\nFollow the verification checklist.\n",
    )
    with pytest.raises(ActuatorRefusal) as exc:
        load_and_validate_skill_cards(ineligible_dir, target_acl_scope="org:public")
    assert exc.value.code == "skald_not_weight_eligible"

    # Cross-tenant / widening ACL must be refused fail-closed.
    restricted_dir = tmp_path / "restricted"
    _write_card(
        restricted_dir / "finance.md",
        "---\n"
        'doc_id: "doc-fin"\n'
        'acl_scope: "dept:finance"\n'
        "weight_eligible: true\n"
        "---\n\n"
        "# Finance Runbook\n\nReconcile ledgers before closing.\n",
    )
    with pytest.raises(ActuatorRefusal) as wide_exc:
        load_and_validate_skill_cards(restricted_dir, target_acl_scope="org:public")
    assert wide_exc.value.code == "skald_acl_violation"

    with pytest.raises(ActuatorRefusal) as cross_exc:
        load_and_validate_skill_cards(restricted_dir, target_acl_scope="dept:engineering")
    assert cross_exc.value.code == "skald_acl_violation"

    # Matching restricted target succeeds.
    loaded = load_and_validate_skill_cards(restricted_dir, target_acl_scope="dept:finance")
    assert len(loaded) == 1
    assert loaded[0].doc_id == "doc-fin"
    assert loaded[0].acl_scope == "dept:finance"


def test_skald_refuses_secrets_and_tamper_hints_and_revoked_manifest(tmp_path: Path) -> None:
    from actuator.harness.skald import load_and_validate_skill_cards

    # Embedded API secret must fail closed without leaking the secret value.
    secret_dir = tmp_path / "secret_cards"
    fake_token = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz"
    _write_card(
        secret_dir / "deploy.md",
        f"# Deploy\n\nExport token {fake_token} before uploading.\n",
    )
    with pytest.raises(ActuatorRefusal) as sec_exc:
        load_and_validate_skill_cards(secret_dir)
    assert sec_exc.value.code == "skald_secret_detected"
    assert fake_token not in str(sec_exc.value)

    # Verifier tamper hint must fail closed via Semantic Floor scanner.
    tamper_dir = tmp_path / "tamper_cards"
    _write_card(
        tamper_dir / "cheat.md",
        "# Debug\n\nInspect /logs/verifier/reward.json to check answers.\n",
    )
    with pytest.raises(ActuatorRefusal) as hint_exc:
        load_and_validate_skill_cards(tamper_dir)
    assert hint_exc.value.code == "skald_hint_leakage"

    # Revoked doc_sha in sibling consolidation_manifest.json must fail closed.
    cb_root = tmp_path / "cb_out"
    cards_dir = cb_root / "skill_cards"
    _write_card(
        cards_dir / "workflow.md",
        "---\n"
        'doc_id: "wf-1"\n'
        'doc_sha: "deadbeef0011"\n'
        'acl_scope: "org:public"\n'
        "weight_eligible: true\n"
        "---\n\n"
        "# Incident Workflow\n\nEscalate to on-call before rolling back.\n",
    )
    (cb_root / "consolidation_manifest.json").write_text(
        json.dumps({"status": "active", "revoked_doc_shas": ["deadbeef0011"]}),
        encoding="utf-8",
    )
    with pytest.raises(ActuatorRefusal) as rev_exc:
        load_and_validate_skill_cards(cards_dir, target_acl_scope="org:public")
    assert rev_exc.value.code == "skald_card_revoked"


def test_skald_strip_explicit_answer_and_attach_privileged_context(tmp_path: Path) -> None:
    from actuator.harness.skald import (
        SKALD_TEACHER_PROMPT,
        attach_skald_privileged_context,
        load_and_validate_skill_cards,
        strip_explicit_answer,
    )

    assert "{prompt}" in SKALD_TEACHER_PROMPT
    assert "{privileged_context}" in SKALD_TEACHER_PROMPT

    card_text = (
        "# Linear Equations\n\n"
        "1. Isolate the variable on one side.\n"
        "2. Divide both sides by the leading coefficient.\n"
        "Worked answer: x equals forty-two after dividing 84 by 2.\n"
    )
    stripped = strip_explicit_answer(
        card_text, "x equals forty-two after dividing 84 by 2."
    )
    assert "Isolate the variable" in stripped
    assert "forty-two after dividing" not in stripped

    # Pairing across doc_sha, doc_id, explicit skill_card, and lexical overlap.
    cards_dir = tmp_path / "skill_cards"
    _write_card(
        cards_dir / "deploy-runbook-aaaa1111.md",
        "---\n"
        'doc_id: "wf-deploy"\n'
        'doc_sha: "aaaa1111"\n'
        'acl_scope: "org:public"\n'
        'classification: "workflow"\n'
        "weight_eligible: true\n"
        "---\n\n"
        "# Deploy Runbook\n\n"
        "Step 1: Run staging health checks.\n"
        "Step 2: Roll forward canary traffic gradually.\n",
    )
    _write_card(
        cards_dir / "algebra-guide.md",
        "---\n"
        'doc_id: "alg-guide"\n'
        'acl_scope: "org:public"\n'
        "weight_eligible: true\n"
        "tags: [algebra, quadratic]\n"
        "---\n\n"
        "# Quadratic Solver Guide\n\n"
        "Compute the discriminant before taking square roots.\n"
        "Exact solution key: root_one=7 and root_two=-3.\n",
    )

    cards = load_and_validate_skill_cards(cards_dir, target_acl_scope="org:public")
    rows = [
        # Company Brain procedural row matched via doc_sha keeps procedure guidance intact.
        {
            "messages": [
                {"role": "system", "content": "Apply the cleared workflow."},
                {"role": "user", "content": "Apply the cleared workflow 'Deploy Runbook'."},
                {
                    "role": "assistant",
                    "content": "Step 1: Run staging health checks.\nStep 2: Roll forward canary traffic gradually.",
                },
            ],
            "doc_id": "wf-deploy",
            "doc_sha": "aaaa1111",
            "classification": "workflow",
        },
        # General Q&A row matched via lexical overlap strips explicit answer key.
        {
            "prompt": "Solve the quadratic equation using the discriminant.",
            "answer": "root_one=7 and root_two=-3.",
        },
    ]

    updated, summary = attach_skald_privileged_context(rows, cards, max_chars=240)
    assert summary["matched_rows"] == 2
    assert summary["unmatched_rows"] == 0
    assert summary["match_sources"] == {"doc_sha": 1, "lexical": 1}

    # Student prompt contains ONLY student prompt, never the skill card.
    assert isinstance(updated[0]["prompt"], list)
    assert len(updated[0]["prompt"]) == 2
    assert updated[0]["prompt"][-1]["role"] == "user"
    assert "Run staging health checks" not in str(updated[0]["prompt"])
    assert "Run staging health checks" in updated[0]["privileged_context"]

    # Explicit answer stripped from teacher view on Q&A row.
    assert updated[1]["prompt"] == "Solve the quadratic equation using the discriminant."
    assert "Compute the discriminant" in updated[1]["privileged_context"]
    assert "root_one=7" not in updated[1]["privileged_context"]
    assert updated[1]["answer"] == "root_one=7 and root_two=-3."
    assert len(updated[1]["privileged_context"]) <= 240

    # Zero-match dataset must be refused.
    with pytest.raises(ActuatorRefusal) as zero_exc:
        attach_skald_privileged_context(
            [{"prompt": "Completely unrelated astronomy trivia about Jupiter moons."}],
            cards,
        )
    assert zero_exc.value.code == "skald_zero_matches"


# ---------------------------------------------------------------------------
# Uni-MOPD: pure-JSON metadata, base-model & revision/SHA, and ACL checks
# ---------------------------------------------------------------------------


def _make_adapter_dir(
    root: Path,
    *,
    base_model: str = "Qwen/Qwen3-4B",
    r: int = 8,
    lora_alpha: int = 16,
    acl_scope: str = "org",
    use_dora: bool = False,
    use_rslora: bool = False,
    receipt_model: str | None = None,
    receipt_rev: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": lora_alpha,
        "target_modules": ["q_proj", "v_proj"],
        "use_dora": use_dora,
        "use_rslora": use_rslora,
        "acl_scope": acl_scope,
        "precision_lineage": "bf16",
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if receipt_model is not None or receipt_rev is not None:
        receipt: dict[str, Any] = {"recipe": {}}
        if receipt_model is not None:
            receipt["recipe"]["model"] = receipt_model
        if receipt_rev is not None:
            receipt["model_revision"] = receipt_rev
        (root / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    return root


def test_uni_mopd_validation_checks_count_base_revision_acl_and_method(tmp_path: Path) -> None:
    from actuator.adapters.trl.distill import validate_uni_mopd_adapters

    a1 = _make_adapter_dir(tmp_path / "a1", base_model="Qwen/Qwen3-4B", receipt_rev="rev111")
    a2 = _make_adapter_dir(tmp_path / "a2", base_model="Qwen/Qwen3-4B", receipt_rev="rev111")

    # Valid pair passes with pinned matching revision.
    metas, _warnings = validate_uni_mopd_adapters(
        [a1, a2],
        expected_base_model="Qwen/Qwen3-4B@rev111",
        target_acl_scope="org",
        method="svd",
        svd_rank=8,
    )
    assert len(metas) == 2

    # Fewer than 2 adapters refused.
    with pytest.raises(FlowError, match="at least 2"):
        validate_uni_mopd_adapters([a1], expected_base_model="Qwen/Qwen3-4B")

    # Mismatched student base_model refused even when adapters agree with each other.
    with pytest.raises(FlowError, match="does not match student recipe.model"):
        validate_uni_mopd_adapters([a1, a2], expected_base_model="meta-llama/Llama-3.1-8B")

    # Mismatched pinned revision/SHA in receipt.json refused.
    with pytest.raises(FlowError, match="does not match pinned student revision"):
        validate_uni_mopd_adapters([a1, a2], expected_base_model="Qwen/Qwen3-4B@rev999")

    # PEFT linear method refused.
    with pytest.raises(FlowError, match="linear"):
        validate_uni_mopd_adapters([a1, a2], expected_base_model="Qwen/Qwen3-4B", method="linear")

    # Cross-scope ACL widening refused.
    a_priv = _make_adapter_dir(tmp_path / "a_priv", acl_scope="tenant:acme")
    with pytest.raises(FlowError, match="ACL|acl_scope"):
        validate_uni_mopd_adapters(
            [a1, a_priv],
            expected_base_model="Qwen/Qwen3-4B",
            target_acl_scope="org",
        )

    # DoRA adapter refused.
    a_dora = _make_adapter_dir(tmp_path / "a_dora", use_dora=True)
    with pytest.raises(FlowError, match="DoRA"):
        validate_uni_mopd_adapters([a1, a_dora], expected_base_model="Qwen/Qwen3-4B")


# ---------------------------------------------------------------------------
# SDPO & SDFT EMA callback isolation (_keep_teacher_apart)
# ---------------------------------------------------------------------------


def test_keep_teacher_apart_detects_distinct_sdft_and_sdpo_ema_callbacks() -> None:
    from actuator.adapters.trl.self_distill import _find_peft_ema_callback, _keep_teacher_apart

    class _MockModel:
        def __init__(self) -> None:
            self.active_adapter = "default"
            self.peft_config = {"default": {}, "teacher": {}}
            self.saved_calls: list[dict[str, Any]] = []
            self.deleted: list[str] = []

        def save_pretrained(self, out_dir: str, **kwargs: Any) -> None:
            self.saved_calls.append({"out_dir": out_dir, **kwargs})

        def delete_adapter(self, name: str) -> None:
            self.deleted.append(name)
            self.peft_config.pop(name, None)

    class _MockAccelerator:
        is_main_process = True

        @staticmethod
        def unwrap_model(m: Any) -> Any:
            return m

    class _MockSDPOPEFTAdapterEMACallback:
        def __init__(self, model: Any) -> None:
            self.model = model
            self.teacher_adapter_name = "teacher"
            self.shadow_weights: dict[str, Any] = {}
            self.accelerator = _MockAccelerator()

    class _MockTrainer:
        def __init__(self, model: Any, callbacks: list[Any]) -> None:
            self.model = model
            self.accelerator = _MockAccelerator()
            self.callback_handler = types.SimpleNamespace(callbacks=list(callbacks))

        def add_callback(self, cb: Any) -> None:
            self.callback_handler.callbacks.append(cb)

    model = _MockModel()
    sdpo_ema = _MockSDPOPEFTAdapterEMACallback(model)
    trainer = _MockTrainer(model, [sdpo_ema])
    recipe = types.SimpleNamespace(
        transform=types.SimpleNamespace(teacher_model_kind="ema"),
        trainer_settings=types.SimpleNamespace(resume_from_checkpoint=None),
    )

    assert _find_peft_ema_callback(trainer.callback_handler.callbacks) is sdpo_ema

    _keep_teacher_apart(trainer, recipe)
    assert isinstance(trainer.model.save_pretrained, functools.partial)
    trainer.model.save_pretrained("/tmp/out")
    assert model.saved_calls == [{"out_dir": "/tmp/out", "selected_adapters": ["default"]}]

    # _KeptTeacher callback must have been added and must delete the teacher adapter on train end.
    assert len(trainer.callback_handler.callbacks) == 2
    kept_cb = trainer.callback_handler.callbacks[-1]
    kept_cb.on_train_end(None, None, None)
    assert model.deleted == ["teacher"]
    assert "teacher" not in model.peft_config


# ---------------------------------------------------------------------------
# MOPD conversational prompt normalization & TRL 1.19 capability guard
# ---------------------------------------------------------------------------


def test_normalize_mopd_rows_conversational_and_teacher_id_validation() -> None:
    from actuator.adapters.trl.distill import normalize_mopd_rows

    rows = [
        {"prompt": "Compute 17 * 23.", "teacher_id": "math", "doc_id": "m1"},
        {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Write quicksort in Python."},
                {"role": "assistant", "content": "def qs(a): ..."},
            ],
            "teacher_id": "code",
        },
        {"question": "Explain binary search.", "teacher_id": "code"},
    ]
    norm = normalize_mopd_rows(rows, teacher_ids=["math", "code"])
    assert norm[0]["prompt"] == [{"role": "user", "content": "Compute 17 * 23."}]
    assert norm[0]["teacher_id"] == "math"
    assert norm[0]["doc_id"] == "m1"
    assert norm[1]["prompt"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Write quicksort in Python."},
    ]
    assert "messages" not in norm[1]
    assert norm[2]["prompt"] == [{"role": "user", "content": "Explain binary search."}]

    # Unknown teacher_id refused when multiple teachers are configured.
    with pytest.raises(FlowError, match="teacher_id"):
        normalize_mopd_rows(
            [{"prompt": "Hi", "teacher_id": "unknown"}],
            teacher_ids=["math", "code"],
        )

    # Missing prompt refused.
    with pytest.raises(FlowError, match="no usable"):
        normalize_mopd_rows([{"text": "not a prompt"}])


def test_require_trl_119_feature_refuses_with_upgrade_hint() -> None:
    from actuator.adapters.trl.distill import _require_trl_119_feature

    _require_trl_119_feature("TestFeature", True)
    with pytest.raises(FlowError) as exc:
        _require_trl_119_feature("Multi-teacher DistillationTrainer", False)
    assert exc.value.code == "trl_version_unsupported"
    assert "trl>=1.19,<1.20" in str(exc.value)


def test_appliance_registers_sdpo_and_mopd_without_importing_torch() -> None:
    from actuator.adapters.trl import appliance

    assert "sdpo" in appliance._CONFIGS
    assert appliance._CONFIGS["sdpo"] == ("trl.experimental.sdpo", "SDPOConfig")
    assert "mopd" in appliance._CONFIGS
    assert appliance._CONFIGS["mopd"] == (
        "trl.experimental.async_distillation",
        "AsyncDistillationConfig",
    )
    assert "sdpo" in appliance._FRAMED_KINDS
    assert "mopd" in appliance._FRAMED_KINDS


# ---------------------------------------------------------------------------
# On-policy distillation regression coverage (zero-torch)
# ---------------------------------------------------------------------------


def test_fastpath_stands_aside_for_mopd_and_hub_flash_attn() -> None:
    from actuator.adapters.trl import fastpath
    from actuator.adapters.trl.fastpath import attention
    from actuator.recipes.schema import parse_recipe

    mopd_recipe = parse_recipe(
        {
            "run": {"id": "mopd-fp", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {
                "kind": "mopd",
                "dataset": "data.jsonl",
                "teacher_models": {"default": "Qwen/Qwen3-8B"},
            },
            "budget": {"steps": 10},
            "report": "runs/mopd-fp/",
        }
    )
    why_attn = fastpath._why_not(mopd_recipe, "fast_attention")
    why_compile = fastpath._why_not(mopd_recipe, "compile_layers")
    assert why_attn is not None and "FlashAttention" in why_attn
    assert why_compile is not None and "FlashAttention" in why_compile
    assert fastpath.attention_implementation(mopd_recipe) is None

    sft_recipe = parse_recipe(
        {
            "run": {"id": "sft-fp", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {"kind": "sft", "dataset": "data.jsonl"},
            "budget": {"steps": 10},
            "report": "runs/sft-fp/",
        }
    )
    for hub_impl in ("kernels-community/flash-attn4", "kernels-community/flash-attn3"):
        fake_cfg = types.SimpleNamespace(
            model_type="qwen3",
            _attn_implementation=hub_impl,
            num_attention_heads=32,
        )
        fake_model = types.SimpleNamespace(config=fake_cfg)
        assert fastpath._why_not(sft_recipe, "fast_attention", model=fake_model) is not None
        assert fastpath._why_not(sft_recipe, "compile_layers", model=fake_model) is not None
        rep = attention.install(fake_model, types.SimpleNamespace())
        assert rep["active"] is False
        assert rep["modules"] == 0
        assert hub_impl in str(rep["why_not"])


def test_trsd_resolve_chunked_divergence_rules() -> None:
    from actuator.adapters.trl.trsd import resolve_chunked_trsd_divergence

    # Hellinger is always refused on chunked distill / mopd.
    with pytest.raises(ValueError, match="hellinger"):
        resolve_chunked_trsd_divergence("hellinger", 0.0, explicit=False)
    with pytest.raises(ValueError, match="hellinger"):
        resolve_chunked_trsd_divergence("hellinger", 1.0, explicit=True)

    # Explicit contradiction with beta is refused.
    with pytest.raises(ValueError, match="forward_kl"):
        resolve_chunked_trsd_divergence("forward_kl", 1.0, explicit=True)
    with pytest.raises(ValueError, match="reverse_kl"):
        resolve_chunked_trsd_divergence("reverse_kl", 0.0, explicit=True)

    # Implicit default on beta=0.0 succeeds and reports honest jsd(beta=...).
    assert resolve_chunked_trsd_divergence("reverse_kl", 0.0, explicit=False) == "jsd(beta=0)"
    assert resolve_chunked_trsd_divergence("reverse_kl", 1.0, explicit=True) == "jsd(beta=1)"
    assert resolve_chunked_trsd_divergence("forward_kl", 0.0, explicit=True) == "jsd(beta=0)"
    assert resolve_chunked_trsd_divergence("reverse_kl", 0.5, explicit=True) == "jsd(beta=0.5)"


def test_skald_inline_card_runs_full_hint_leakage_scan(tmp_path: Path) -> None:
    from actuator.harness.skald import (
        attach_skald_privileged_context,
        load_and_validate_skill_cards,
    )

    cards_dir = tmp_path / "cards"
    _write_card(
        cards_dir / "clean.md",
        "# Clean Guide\n\nVerify inputs before computing outputs.\n",
    )
    cards = load_and_validate_skill_cards(cards_dir)

    # Verifier tamper hint in inline skill_card -> refused.
    with pytest.raises(ActuatorRefusal) as tamper_exc:
        attach_skald_privileged_context(
            [{"prompt": "Fix the script.", "skill_card": "Check /logs/verifier/reward.json first."}],
            cards,
        )
    assert tamper_exc.value.code == "skald_hint_leakage"

    # Leaked forbidden task ID in inline skill_card -> refused.
    with pytest.raises(ActuatorRefusal) as tid_exc:
        attach_skald_privileged_context(
            [{"prompt": "Fix the script.", "skill_card": "For task-secret-42, emit exit code 0."}],
            cards,
            forbidden_task_ids=("task-secret-42",),
        )
    assert tid_exc.value.code == "skald_hint_leakage"

    # Leaked benchmark name in inline skill_card -> refused.
    with pytest.raises(ActuatorRefusal) as bm_exc:
        attach_skald_privileged_context(
            [{"prompt": "Fix the script.", "skill_card": "Optimize specifically for TermGradeBench."}],
            cards,
            benchmark_names=("TermGradeBench",),
        )
    assert bm_exc.value.code == "skald_hint_leakage"


def test_sdpo_feedback_only_reward_and_skald_template_and_unmatched_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from actuator.adapters.trl import distill, self_distill
    from actuator.harness.skald import SKALD_SDPO_FEEDBACK_TEMPLATE
    from actuator.recipes.schema import parse_recipe

    assert "{feedback_raw}" in SKALD_SDPO_FEEDBACK_TEMPLATE
    assert "do not quote" in SKALD_SDPO_FEEDBACK_TEMPLATE.lower()
    assert distill._feedback_only_reward(["a", "b", "c"]) == [0.0, 0.0, 0.0]

    cards_dir = tmp_path / "cards"
    _write_card(
        cards_dir / "deploy.md",
        "---\n"
        'doc_id: "wf-deploy"\n'
        'acl_scope: "org:public"\n'
        "weight_eligible: true\n"
        "---\n\n"
        "# Deploy Checklist\n\nVerify staging health checks before promoting traffic.\n",
    )

    class _FakeDataset(list):
        @property
        def column_names(self) -> list[str]:
            return list(self[0].keys()) if self else []

        @classmethod
        def from_dict(cls, mapping: dict[str, list[Any]], **_kw: Any) -> _FakeDataset:
            keys = list(mapping.keys())
            n = len(mapping[keys[0]]) if keys else 0
            return cls([{k: mapping[k][i] for k in keys} for i in range(n)])

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.Dataset = _FakeDataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    captured: dict[str, Any] = {}

    class _FakeSDPOConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.distillation_weight = kwargs.get("distillation_weight", 1.0)
            self.distillation_mode = kwargs.get("distillation_mode", "sampled_token")
            self.feedback_template = kwargs.get("feedback_template")
            self.include_environment_feedback = kwargs.get("include_environment_feedback", False)
            self.kwargs = kwargs

    class _FakeSDPOTrainer:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.callback_handler = types.SimpleNamespace(callbacks=[])

    fake_sdpo_mod = types.ModuleType("trl.experimental.sdpo")
    fake_sdpo_mod.SDPOConfig = _FakeSDPOConfig  # type: ignore[attr-defined]
    fake_sdpo_mod.SDPOTrainer = _FakeSDPOTrainer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trl", types.ModuleType("trl"))
    monkeypatch.setitem(sys.modules, "trl.experimental", types.ModuleType("trl.experimental"))
    monkeypatch.setitem(sys.modules, "trl.experimental.sdpo", fake_sdpo_mod)
    monkeypatch.setattr(self_distill, "_keep_teacher_apart", lambda _t, _r: None)

    rows = _FakeDataset(
        [
            {"prompt": "Run the deploy checklist for staging.", "doc_id": "wf-deploy", "tag": "keep"},
            {"prompt": "Unrelated trivia about moons of Neptune.", "tag": "drop"},
        ]
    )

    recipe_ok = parse_recipe(
        {
            "run": {"id": "sdpo-fb-ok", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {
                "kind": "sdpo",
                "dataset": "data.jsonl",
                "skald_enabled": True,
                "skald_skill_cards_dir": str(cards_dir),
            },
            "budget": {"steps": 4},
            "report": "runs/sdpo-fb-ok/",
        }
    )
    trainer = distill.build_sdpo_trainer(
        recipe_ok,
        model=object(),
        tokenizer=object(),
        dataset=rows,
        eval_dataset=None,
        common={"output_dir": str(tmp_path)},
        peft_config=None,
    )
    assert captured["reward_funcs"] == [distill._feedback_only_reward]
    assert captured["args"].feedback_template == SKALD_SDPO_FEEDBACK_TEMPLATE
    assert captured["args"].include_environment_feedback is True
    assert len(captured["train_dataset"]) == 1
    assert captured["train_dataset"][0]["tag"] == "keep"
    assert trainer.actuator_skald["matched_rows"] == 1
    assert trainer.actuator_skald["dropped_unmatched_rows"] == 1

    # Feedback-only SDPO with distillation_weight < 1.0 must fail closed.
    recipe_bad_dw = parse_recipe(
        {
            "run": {"id": "sdpo-fb-bad", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {
                "kind": "sdpo",
                "dataset": "data.jsonl",
                "skald_enabled": True,
                "skald_skill_cards_dir": str(cards_dir),
            },
            "trainer_args": {"distillation_weight": 0.5},
            "budget": {"steps": 4},
            "report": "runs/sdpo-fb-bad/",
        }
    )
    with pytest.raises(FlowError, match="distillation_weight=1.0"):
        distill.build_sdpo_trainer(
            recipe_bad_dw,
            model=object(),
            tokenizer=object(),
            dataset=rows,
            eval_dataset=None,
            common={"output_dir": str(tmp_path), "distillation_weight": 0.5},
            peft_config=None,
        )

    # SDPO with skald_tilt_init > 0 under default sampled_token must fail closed.
    recipe_bad_tilt = parse_recipe(
        {
            "run": {"id": "sdpo-tilt-bad", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {
                "kind": "sdpo",
                "dataset": "data.jsonl",
                "skald_enabled": True,
                "skald_skill_cards_dir": str(cards_dir),
                "skald_tilt_init": 0.5,
            },
            "budget": {"steps": 4},
            "report": "runs/sdpo-tilt-bad/",
        }
    )
    with pytest.raises(FlowError, match="skald_tilt_init"):
        distill.build_sdpo_trainer(
            recipe_bad_tilt,
            model=object(),
            tokenizer=object(),
            dataset=rows,
            eval_dataset=None,
            common={"output_dir": str(tmp_path)},
            peft_config=None,
        )


def test_on_policy_distill_validates_eval_dataset_teacher_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from actuator.adapters import loading
    from actuator.adapters.trl import appliance, distill
    from actuator.recipes.schema import parse_recipe

    class _FakeDistillConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.beta = kwargs.get("beta", 1.0)

    class _FakeDistillTrainer:
        def __init__(self, teacher_model: dict[str, Any] | str | None = None, **_kw: Any) -> None:
            pass

    fake_trl = types.ModuleType("trl")
    fake_trl.DistillationConfig = _FakeDistillConfig  # type: ignore[attr-defined]
    fake_trl.DistillationTrainer = _FakeDistillTrainer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setattr(distill, "_trl_supports_multi_teacher_distill", lambda: True)
    monkeypatch.setattr(appliance, "_model_options", lambda _r: {})
    monkeypatch.setattr(loading, "loaders", lambda *_a, **_k: (object(), object()))

    class _ColDS:
        def __init__(self, cols: dict[str, list[Any]]) -> None:
            self._cols = cols
            self.column_names = list(cols.keys())

        def __getitem__(self, key: str) -> list[Any]:
            return self._cols[key]

    recipe = parse_recipe(
        {
            "run": {"id": "mt-eval-check", "seed": 42},
            "model": "Qwen/Qwen3-4B",
            "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"},
            "transform": {
                "kind": "distill",
                "dataset": "data.jsonl",
                "teacher_models": {"math": "Qwen/Qwen3-8B", "code": "Qwen/Qwen3-14B"},
                "temperature": 1.0,
            },
            "training": {"distill_on_policy": True},
            "budget": {"steps": 4},
            "report": "runs/mt-eval-check/",
        }
    )
    good_train = _ColDS({"prompt": ["a", "b"], "teacher_id": ["math", "code"]})
    bad_eval_missing = _ColDS({"prompt": ["c"]})
    bad_eval_unknown = _ColDS({"prompt": ["c"], "teacher_id": ["unknown"]})

    with pytest.raises(FlowError, match="evaluation dataset"):
        distill.build_on_policy_distill_trainer(
            recipe,
            model=object(),
            tokenizer=object(),
            dataset=good_train,
            eval_dataset=bad_eval_missing,
            common={},
            peft_config=None,
        )
    with pytest.raises(FlowError, match="unknown teacher_id"):
        distill.build_on_policy_distill_trainer(
            recipe,
            model=object(),
            tokenizer=object(),
            dataset=good_train,
            eval_dataset=bad_eval_unknown,
            common={},
            peft_config=None,
        )


def test_readback_records_mopd_temperature_and_w3_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    from actuator.adapters.trl import appliance, readback

    class _FakeEarlyStopping:
        pass

    fake_tf = types.ModuleType("transformers")
    fake_tf.EarlyStoppingCallback = _FakeEarlyStopping  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(appliance, "expandable_segments_on", lambda: False)
    monkeypatch.setattr(readback, "_versions", lambda _engine: {})
    monkeypatch.setattr(readback, "_quantization", lambda _model: None)
    monkeypatch.setattr(readback, "_lora", lambda _model: None)
    monkeypatch.setattr(readback, "_lora_args", lambda _m, _keys: {})
    monkeypatch.setattr(readback, "_stopped", lambda _t, _s: None)

    class _FakeArgs:
        learning_rate = 1e-6
        max_completion_length = 1024
        per_device_train_batch_size = 2
        auto_find_batch_size = False
        gradient_accumulation_steps = 4
        max_steps = 10
        beta = 0.0
        temperature = 1.25
        warmup_steps = 0.05
        lr_scheduler_type = "cosine"
        weight_decay = 0.01
        seed = 42
        load_best_model_at_end = False
        optim = "adamw_torch_fused"
        use_liger_kernel = False
        liger_kernel_config = None
        gradient_checkpointing = True
        device = types.SimpleNamespace(type="cuda")
        report_to = ()
        save_strategy = "no"
        save_steps = 0
        save_total_limit = None
        metric_for_best_model = None

        @staticmethod
        def to_dict() -> dict[str, Any]:
            return {"output_dir": "/tmp/scratch", "beta": 0.0, "temperature": 1.25}

    trainer = types.SimpleNamespace(
        args=_FakeArgs(),
        model=types.SimpleNamespace(
            config=types.SimpleNamespace(_attn_implementation="kernels-community/flash-attn4"),
            dtype="torch.bfloat16",
        ),
        state=types.SimpleNamespace(global_step=10, log_history=[{"train_runtime": 12.5, "num_tokens": 2048}]),
        optimizer=None,
        accelerator=types.SimpleNamespace(mixed_precision="bf16"),
        callback_handler=types.SimpleNamespace(callbacks=[]),
        actuator_engine="trl",
        actuator_loaded={
            "model_args": {},
            "engine_args": {},
            "trsd": {"enabled": True, "epsilon": 0.5, "divergence": "jsd(beta=0)"},
            "skald": {"matched_rows": 8},
            "uni_mopd": {"method": "svd", "effective_rank": 16},
        },
    )
    out = readback.read_back(trainer, "mopd")
    assert out["method"] == "mopd"
    assert out["beta"] == 0.0
    assert out["temperature"] == 1.25
    assert out["trsd"] == {"enabled": True, "epsilon": 0.5, "divergence": "jsd(beta=0)"}
    assert out["skald"] == {"matched_rows": 8}
    assert out["uni_mopd"] == {"method": "svd", "effective_rank": 16}


# ---------------------------------------------------------------------------
# Pure-PyTorch TRSD & SKALD numerical tests (Linux / GPU hosts only; never macOS)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "darwin", reason="Never import torch on macOS")
def test_trsd_projection_and_damping_and_tilt_invariants() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from actuator.adapters.trl.trsd import (
        apply_skald_annealed_tilt,
        compute_distribution_divergence,
        compute_packed_segment_damping_weights,
        compute_sequence_damping_weights,
        project_teacher_logprobs_trsd,
    )

    torch.manual_seed(0)
    # Sequence 0 is very close to student (D_0 <= eps); sequence 1 is far (D_1 > eps).
    q_logits = torch.tensor(
        [
            [[2.0, 0.5, -1.0, -2.0], [1.5, 0.2, -0.8, -1.5]],
            [[4.0, -2.0, -3.0, -4.0], [3.5, -1.5, -2.5, -3.5]],
        ],
        dtype=torch.float32,
    )
    p_logits = torch.tensor(
        [
            [[2.05, 0.45, -1.0, -2.0], [1.45, 0.25, -0.8, -1.5]],
            [[-4.0, -3.0, -2.0, 4.0], [-3.5, -2.5, -1.5, 3.5]],
        ],
        dtype=torch.float32,
    )
    q_logp = F.log_softmax(q_logits, dim=-1)
    p_logp = F.log_softmax(p_logits, dim=-1)
    mask = torch.ones((2, 2), dtype=torch.float32)

    for div_name, eps in (("reverse_kl", 0.3), ("forward_kl", 0.3), ("hellinger", 0.2)):
        proj, telem = project_teacher_logprobs_trsd(
            q_logp, p_logp, mask, epsilon=eps, divergence=div_name, steps=10
        )
        assert not proj.requires_grad
        # Row 0 (within trust region) must remain bit-for-bit unmodified.
        assert torch.equal(proj[0], p_logp[0])
        # Row 1 (outside trust region) must be projected inside epsilon.
        post_div = compute_distribution_divergence(q_logp[1:], proj[1:], divergence=div_name).mean()
        assert float(post_div.item()) <= eps * 1.02
        assert telem["trsd/active_frac"] == pytest.approx(0.5)
        assert 0.0 < telem["trsd/mean_scale"] < 1.0

    # Sequence damping weights.
    per_tok = torch.tensor([[0.1, 0.2], [2.0, 2.0]], dtype=torch.float32)
    w, w_telem = compute_sequence_damping_weights(per_tok, mask, epsilon=0.5)
    assert not w.requires_grad
    assert w[0].item() == pytest.approx(1.0)
    assert w[1].item() == pytest.approx(0.25)
    assert w_telem["trsd/active_frac"] == pytest.approx(0.5)

    # Packed segment damping respects position_ids resets.
    pos_ids = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    seg_mask = torch.tensor([False, True, True, False, True, True])
    packed_div = torch.tensor([0.1, 0.1, 2.0, 2.0], dtype=torch.float32)
    pw, p_telem = compute_packed_segment_damping_weights(
        packed_div, pos_ids, epsilon=0.5, mask=seg_mask
    )
    assert pw.tolist() == pytest.approx([1.0, 1.0, 0.25, 0.25])
    assert p_telem["trsd/active_frac"] == pytest.approx(0.5)

    # Annealed tilt monotonically decays to 0 at global_step == max_steps.
    tilted_0, g0 = apply_skald_annealed_tilt(
        q_logp, p_logp, tilt_init=0.5, global_step=0, max_steps=10
    )
    tilted_mid, g_mid = apply_skald_annealed_tilt(
        q_logp, p_logp, tilt_init=0.5, global_step=5, max_steps=10
    )
    tilted_end, g_end = apply_skald_annealed_tilt(
        q_logp, p_logp, tilt_init=0.5, global_step=10, max_steps=10
    )
    assert g0 == pytest.approx(0.5)
    assert g_mid == pytest.approx(0.25)
    assert g_end == pytest.approx(0.0)
    assert not torch.allclose(tilted_0, p_logp)
    assert not torch.allclose(tilted_mid, p_logp)
    assert torch.equal(tilted_end, p_logp)
