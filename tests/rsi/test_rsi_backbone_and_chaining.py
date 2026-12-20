"""Unit tests for shared-backbone MoE LoRA, zero-merge adapter chaining + envelope parity +
DPO/GRPO/SDFT reference semantics, trace decontamination/hygiene, and additive schema fields.

Pure zero-torch test suite using tiny mock module trees (never imports PyTorch or downloads weights).
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from actuator.data.quality import (
    apply_long_trace_policy,
    augment_entity_renaming,
    exclude_datasets_of,
)
from actuator.errors import ActuatorRefusal
from actuator.recipes.compat import check_compatibility
from actuator.recipes.memory import (
    SHARED_BACKBONE_TARGET,
    Settings,
    _adapted,
    _Count,
    _Shape,
    experts_adapted,
    freezes_moe_router,
    is_moe_router_name,
    is_routed_expert_name,
    is_shared_backbone_targets,
    resolve_shared_backbone_modules,
    shared_backbone_linear,
    validate_init_adapter_envelope,
)
from actuator.recipes.schema import (
    INIT_ADAPTER_ALLOWED_KINDS,
    ApplianceRecipe,
    BudgetSection,
    LoRASettings,
    TrainingSettings,
    TransformSection,
    training_defaults,
)

# ---------------------------------------------------------------------------
# Lightweight zero-torch mock model helpers
# ---------------------------------------------------------------------------


class _FakeParam:
    def __init__(self, shape: tuple[int, ...], *, requires_grad: bool = True) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.requires_grad = requires_grad


class _FakeLinear:
    def __init__(self, in_features: int = 64, out_features: int = 64) -> None:
        self.in_features = in_features
        self.out_features = out_features

    def named_children(self) -> list[tuple[str, Any]]:
        return []


class _FakeModule:
    def __init__(
        self,
        *,
        modules_map: dict[str, Any],
        params_map: dict[str, dict[str, _FakeParam]] | None = None,
        config: Any = None,
        output_embedding: Any = None,
        is_loaded_in_4bit: bool = False,
    ) -> None:
        self._modules_map = modules_map
        self._params_map = params_map or {}
        self.config = config
        self._output_embedding = output_embedding
        self.is_loaded_in_4bit = is_loaded_in_4bit

    def named_modules(self) -> list[tuple[str, Any]]:
        return list(self._modules_map.items())

    def modules(self) -> list[Any]:
        return list(self._modules_map.values())

    def get_output_embeddings(self) -> Any:
        return self._output_embedding

    def named_parameters(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for prefix, pdict in self._params_map.items():
            for pname, pval in pdict.items():
                full = f"{prefix}.{pname}" if prefix else pname
                out.append((full, pval))
        return out


class _FakeExpertsContainer:
    def __init__(self) -> None:
        self._params = {
            "gate_up_proj": _FakeParam((8, 64, 128)),
            "down_proj": _FakeParam((8, 64, 64)),
        }

    def named_parameters(self, recurse: bool = True) -> list[tuple[str, Any]]:
        return list(self._params.items())


def _build_hybrid_moe_model() -> _FakeModule:
    lm_head = _FakeLinear(64, 1000)
    experts_3d = _FakeExpertsContainer()
    modules: dict[str, Any] = {
        "": object(),
        "model": object(),
        "model.embed_tokens": object(),
        # Layer 0: Full attention + residual mix + MoE with shared_expert + 2D routed experts + router
        "model.layers.0": object(),
        "model.layers.0.self_attn.q_proj": _FakeLinear(),
        "model.layers.0.self_attn.k_proj": _FakeLinear(),
        "model.layers.0.self_attn.v_proj": _FakeLinear(),
        "model.layers.0.self_attn.o_proj": _FakeLinear(),
        "model.layers.0.self_attn.indexer.index_qk_proj": _FakeLinear(),
        "model.layers.0.input_mix_proj": _FakeLinear(),
        "model.layers.0.block_inject_proj": _FakeLinear(),
        "model.layers.0.mlp.gate": _FakeLinear(64, 8),  # MoE router
        "model.layers.0.mlp.shared_expert_gate": _FakeLinear(64, 1),  # always excluded
        "model.layers.0.mlp.shared_expert.gate_proj": _FakeLinear(),
        "model.layers.0.mlp.shared_expert.up_proj": _FakeLinear(),
        "model.layers.0.mlp.shared_expert.down_proj": _FakeLinear(),
        "model.layers.0.mlp.experts.0.gate_proj": _FakeLinear(),
        "model.layers.0.mlp.experts.0.up_proj": _FakeLinear(),
        "model.layers.0.mlp.experts.0.down_proj": _FakeLinear(),
        "model.layers.0.mlp.experts.1.gate_proj": _FakeLinear(),
        # Layer 1: Linear-attention / DeltaNet + block_sparse_moe (3D fused experts + shared_experts + router)
        "model.layers.1": object(),
        "model.layers.1.linear_attn.in_proj_qkv": _FakeLinear(),
        "model.layers.1.linear_attn.in_proj_z": _FakeLinear(),
        "model.layers.1.linear_attn.out_proj": _FakeLinear(),
        "model.layers.1.linear_attn.key_proj": _FakeLinear(),
        "model.layers.1.linear_attn.value_proj": _FakeLinear(),
        "model.layers.1.block_sparse_moe.router.layer": _FakeLinear(64, 8),
        "model.layers.1.block_sparse_moe.shared_experts.gate_proj": _FakeLinear(),
        "model.layers.1.block_sparse_moe.shared_experts.up_proj": _FakeLinear(),
        "model.layers.1.block_sparse_moe.shared_experts.down_proj": _FakeLinear(),
        "model.layers.1.block_sparse_moe.experts": experts_3d,
        "model.layers.1.block_sparse_moe.experts.0.w1": _FakeLinear(),
        "lm_head": lm_head,
    }
    cfg = types.SimpleNamespace(
        model_type="qwen3_moe",
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=1000,
        _name_or_path="org/hybrid-moe",
    )
    return _FakeModule(modules_map=modules, config=cfg, output_embedding=lm_head)


def _build_dense_model() -> _FakeModule:
    lm_head = _FakeLinear(64, 1000)
    modules: dict[str, Any] = {
        "": object(),
        "model.layers.0.self_attn.q_proj": _FakeLinear(),
        "model.layers.0.self_attn.k_proj": _FakeLinear(),
        "model.layers.0.self_attn.v_proj": _FakeLinear(),
        "model.layers.0.self_attn.o_proj": _FakeLinear(),
        "model.layers.0.mlp.gate_proj": _FakeLinear(),
        "model.layers.0.mlp.up_proj": _FakeLinear(),
        "model.layers.0.mlp.down_proj": _FakeLinear(),
        "lm_head": lm_head,
    }
    cfg = types.SimpleNamespace(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        vocab_size=1000,
        _name_or_path="org/dense-model",
    )
    return _FakeModule(modules_map=modules, config=cfg, output_embedding=lm_head)


def _make_recipe(
    *,
    kind: str = "sft",
    model: str = "org/hybrid-moe",
    targets: Any = "shared-backbone",
    lora: LoRASettings | None = None,
    no_lora: bool = False,
    engine: str | None = "actuator",
    init_adapter_path: str | None = None,
    allow_init_adapter_mismatch: bool = False,
    quantization: str | None = None,
    training_extra: dict[str, Any] | None = None,
    transform_extra: dict[str, Any] | None = None,
) -> ApplianceRecipe:
    t_kwargs: dict[str, Any] = {"kind": kind, "dataset": "train.jsonl"}
    if kind == "grpo":
        t_kwargs["reward"] = "verifier:math"
    if init_adapter_path is not None:
        t_kwargs["init_adapter_path"] = init_adapter_path
    if allow_init_adapter_mismatch:
        t_kwargs["allow_init_adapter_mismatch"] = True
    if transform_extra:
        t_kwargs.update(transform_extra)

    tr_kwargs: dict[str, Any] = {}
    if engine is not None:
        tr_kwargs["engine"] = engine
    if training_extra:
        tr_kwargs.update(training_extra)

    eff_lora = None if no_lora else (lora if lora is not None else LoRASettings(targets=targets))
    return ApplianceRecipe(
        model=model,
        quantization=quantization,
        lora=eff_lora,
        transform=TransformSection(**t_kwargs),
        training=TrainingSettings(**tr_kwargs) if tr_kwargs else None,
        budget=BudgetSection(steps=10),
    )


def _write_adapter_dir(
    tmp_path: Path,
    cfg: dict[str, Any],
    *,
    envelope: dict[str, Any] | None = None,
    name: str = "stage1_adapter",
) -> Path:
    adp_dir = tmp_path / name
    adp_dir.mkdir(parents=True, exist_ok=True)
    (adp_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if envelope is not None:
        (adp_dir / "actuator_envelope.json").write_text(json.dumps(envelope), encoding="utf-8")
    return adp_dir


# ---------------------------------------------------------------------------
# 1. Single-resolver shared-backbone MoE LoRA tests
# ---------------------------------------------------------------------------


def test_shared_backbone_resolver_excludes_routed_experts_routers_and_excluded_leaves() -> None:
    model = _build_hybrid_moe_model()
    resolved = resolve_shared_backbone_modules(model)

    expected_included = {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.input_mix_proj",
        "model.layers.0.block_inject_proj",
        "model.layers.0.mlp.shared_expert.gate_proj",
        "model.layers.0.mlp.shared_expert.up_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
        "model.layers.1.linear_attn.in_proj_qkv",
        "model.layers.1.linear_attn.in_proj_z",
        "model.layers.1.linear_attn.out_proj",
        "model.layers.1.linear_attn.key_proj",
        "model.layers.1.linear_attn.value_proj",
        "model.layers.1.block_sparse_moe.shared_experts.gate_proj",
        "model.layers.1.block_sparse_moe.shared_experts.up_proj",
        "model.layers.1.block_sparse_moe.shared_experts.down_proj",
    }
    assert resolved == expected_included

    # Never bare leaf names (prevents PEFT/experts_adapted routed expert bleed).
    assert all("." in path for path in resolved)
    assert all(not is_routed_expert_name(path) for path in resolved)
    assert all(not is_moe_router_name(path) for path in resolved)
    assert "model.layers.0.mlp.gate" not in resolved
    assert "model.layers.1.block_sparse_moe.router.layer" not in resolved
    assert "model.layers.0.mlp.shared_expert_gate" not in resolved
    assert "model.layers.0.self_attn.indexer.index_qk_proj" not in resolved
    assert "model.layers.0.mlp.experts.0.gate_proj" not in resolved
    assert "model.layers.1.block_sparse_moe.experts.0.w1" not in resolved
    assert "lm_head" not in resolved

    # Direct pure-name selector matches the exact same contract.
    direct = shared_backbone_linear(
        [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.shared_expert_gate",
            "model.layers.0.mlp.gate",
            "model.layers.0.mlp.experts.0.gate_proj",
            "lm_head",
        ],
        "qwen3_moe",
        "Qwen3MoeForCausalLM",
    )
    assert direct == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.shared_expert.gate_proj",
    }


def test_shared_backbone_dense_model_matches_all_non_excluded_linears() -> None:
    dense = _build_dense_model()
    resolved = resolve_shared_backbone_modules(dense)
    assert resolved == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    }


def test_shared_backbone_experts_adapted_and_router_freeze_across_all_methods() -> None:
    assert is_shared_backbone_targets(SHARED_BACKBONE_TARGET) is True
    assert is_shared_backbone_targets("all-linear") is False
    assert is_shared_backbone_targets(("q_proj", "v_proj")) is False

    # experts_adapted MUST be False for shared-backbone.
    assert experts_adapted("shared-backbone", 0.0, {}) is False
    assert experts_adapted("all-linear", 0.0, {}) is True

    # freezes_moe_router MUST be True across ALL methods under shared-backbone.
    for kind in ("sft", "dpo", "kto", "orpo", "simpo", "grpo", "self_distill", "sdpo"):
        rec = _make_recipe(kind=kind, targets="shared-backbone")
        assert freezes_moe_router(rec) is True, f"freezes_moe_router should be True for {kind}"

    # Verify _expert_parameters also returns empty set for shared-backbone.
    from actuator.adapters.trl.methods import _expert_parameters

    moe_model = _build_hybrid_moe_model()
    assert _expert_parameters(moe_model, "shared-backbone") == set()
    assert _expert_parameters(moe_model, "all-linear") == {
        "model.layers.1.block_sparse_moe.experts.gate_up_proj",
        "model.layers.1.block_sparse_moe.experts.down_proj",
    }


def test_shared_backbone_memory_and_param_accounting() -> None:
    moe_shape = _Shape(
        vocab=32000,
        hidden=2048,
        layers=8,
        intermediate=4096,
        heads=16,
        kv_heads=4,
        head_dim=128,
        tied=False,
        dtype="bfloat16",
        stored4=False,
        mxfp4=False,
        num_experts=16,
        experts_per_tok=2,
        moe_intermediate=1024,
        shared_experts=1,
        first_k_dense=1,
    )
    s_all = Settings(
        lora=True,
        dtype="bfloat16",
        batch=2,
        length=512,
        lora_targets="all-linear",
        lora_experts=True,
    )
    s_shared = Settings(
        lora=True,
        dtype="bfloat16",
        batch=2,
        length=512,
        lora_targets="shared-backbone",
        lora_experts=experts_adapted("shared-backbone", 0.0, {}),
    )
    feat_all = moe_shape.adapter_features(s_all)
    feat_shared = moe_shape.adapter_features(s_shared)
    # shared-backbone must include attention + dense + shared_experts but NOT the 16 routed experts.
    assert feat_shared > 0
    assert feat_shared < feat_all
    moe_mlp_feat = sum(a + b for a, b in moe_shape.mlp_modules(1024).values())
    assert feat_all - feat_shared == moe_shape.moe_layers * moe_shape.num_experts * moe_mlp_feat

    # _Count / _adapted accounting
    count = _Count(
        parameters=100_000,
        quantizable=80_000,
        experts=50_000,
        adapted=(
            ("model.layers.0.self_attn.q_proj", 128),
            ("model.layers.0.mlp.shared_expert.gate_proj", 256),
            ("model.layers.0.mlp.gate", 72),
            ("model.layers.0.mlp.experts.0.gate_proj", 512),
            ("model.layers.0.mlp.shared_expert_gate", 65),
        ),
        expert_features=(("gate_up_proj", 4096), ("down_proj", 2048)),
        kind="qwen3_moe Qwen3MoeForCausalLM",
        leaves=(),
        tied=False,
        stored4=False,
        mxfp4=False,
        vocab=32000,
        hidden=2048,
        layers=8,
        dtype="bfloat16",
    )
    assert _adapted(count, s_shared, experts_held=False) == 128 + 256


def test_shared_backbone_engine_and_compat_refusals() -> None:
    with pytest.raises(ValidationError, match="unsloth"):
        _make_recipe(targets="shared-backbone", engine="unsloth")
    with pytest.raises(ValidationError, match="mlx"):
        _make_recipe(targets="shared-backbone", engine="mlx")
    with pytest.raises(ValidationError, match="moe_router"):
        _make_recipe(
            kind="grpo",
            targets="shared-backbone",
            training_extra={"moe_router": "train"},
        )

    rep_unsloth = check_compatibility(
        {
            "model": "org/moe",
            "lora": {"targets": "shared-backbone"},
            "training": {"engine": "unsloth"},
            "transform": {"kind": "sft", "dataset": "d.jsonl"},
            "budget": {"steps": 5},
        }
    )
    assert any(f.code == "shared_backbone_unsloth_unsupported" for f in rep_unsloth.findings)

    rep_mlx = check_compatibility(
        {
            "model": "org/moe",
            "lora": {"targets": "shared-backbone"},
            "training": {"engine": "mlx"},
            "transform": {"kind": "sft", "dataset": "d.jsonl"},
            "budget": {"steps": 5},
        }
    )
    assert any(f.code == "shared_backbone_mlx_unsupported" for f in rep_mlx.findings)


def test_peft_config_for_and_scope_peft_shared_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    @dataclasses.dataclass
    class _StubLoraConfig:
        r: int = 16
        lora_alpha: float = 16.0
        lora_dropout: float = 0.0
        target_modules: Any = "all-linear"
        target_parameters: Any = None
        exclude_modules: Any = None
        layers_to_transform: Any = None
        task_type: str = "CAUSAL_LM"

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = _StubLoraConfig  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    from actuator.adapters.trl import appliance, methods

    monkeypatch.setattr(appliance, "experts_held", lambda _m: (0, 0))
    model = _build_hybrid_moe_model()
    recipe = _make_recipe(kind="sft", targets="shared-backbone")
    cfg = methods.peft_config_for(recipe, model)
    assert isinstance(cfg.target_modules, list)
    assert cfg.target_parameters is None
    assert "model.layers.0.mlp.shared_expert.gate_proj" in cfg.target_modules
    assert "model.layers.1.linear_attn.in_proj_qkv" in cfg.target_modules
    assert "model.layers.1.block_sparse_moe.shared_experts.gate_proj" in cfg.target_modules
    assert all(not is_routed_expert_name(m) for m in cfg.target_modules)
    assert all(not is_moe_router_name(m) for m in cfg.target_modules)

    # Also verify _scope_peft_to_layers handles literal "shared-backbone" cleanly.
    layer0 = model._modules_map["model.layers.0"]
    layer1 = model._modules_map["model.layers.1"]
    cb_cfg = _StubLoraConfig(target_modules="shared-backbone")
    appliance._scope_peft_to_layers(cb_cfg, model, [layer0, layer1], [0])
    assert all(p.startswith("model.layers.0.") for p in cb_cfg.target_modules)
    assert "model.layers.0.mlp.shared_expert.gate_proj" in cb_cfg.target_modules
    assert all(not is_routed_expert_name(p) for p in cb_cfg.target_modules)


# ---------------------------------------------------------------------------
# 2. Zero-merge multi-stage adapter chaining & envelope parity tests
# ---------------------------------------------------------------------------


def test_init_adapter_path_schema_kinds_and_engine_guards() -> None:
    for kind in ("sft", "dpo", "simpo", "kto", "orpo", "grpo", "self_distill", "sdpo"):
        rec = _make_recipe(kind=kind, init_adapter_path="/tmp/stage1")
        assert rec.transform.init_adapter_path == "/tmp/stage1"

    assert {"sdft", "trace_sft", "trace_repair"} <= INIT_ADAPTER_ALLOWED_KINDS

    with pytest.raises(ValidationError, match="init_adapter_path"):
        _make_recipe(kind="embed", init_adapter_path="/tmp/stage1")
    with pytest.raises(ValidationError, match="lora:"):
        _make_recipe(kind="sft", no_lora=True, init_adapter_path="/tmp/stage1")
    with pytest.raises(ValidationError, match="unsloth"):
        _make_recipe(kind="sft", engine="unsloth", init_adapter_path="/tmp/stage1")
    with pytest.raises(ValidationError, match="mlx"):
        _make_recipe(kind="sft", engine="mlx", init_adapter_path="/tmp/stage1")
    with pytest.raises(ValidationError, match="init_adapter_path"):
        _make_recipe(
            kind="self_distill",
            transform_extra={"teacher_model_kind": "init_adapter"},
        )


def test_validate_init_adapter_envelope_checks_all_fields_and_override(tmp_path: Path) -> None:
    model = _build_hybrid_moe_model()
    sb_targets = sorted(resolve_shared_backbone_modules(model))
    base_cfg = {
        "base_model_name_or_path": "org/hybrid-moe",
        "revision": "rev-1",
        "r": 16,
        "lora_alpha": 16.0,
        "target_modules": sb_targets,
    }
    base_env = {
        "quantization": "none",
        "vocab_size": 1000,
        "chat_template": "org/chat-tpl",
        "enable_thinking": True,
        "assistant_only_loss": True,
    }
    adp_dir = _write_adapter_dir(tmp_path, base_cfg, envelope=base_env)
    recipe = _make_recipe(
        kind="dpo",
        model="org/hybrid-moe@rev-1",
        targets="shared-backbone",
        init_adapter_path=str(adp_dir),
        training_extra={
            "chat_template": "org/chat-tpl",
            "enable_thinking": True,
        },
    )
    meta = {
        "vocab_size": 1000,
        "resolved_targets": sb_targets,
        "assistant_only_loss": True,
    }
    ok_res = validate_init_adapter_envelope(adp_dir, recipe, model_meta=meta)
    assert ok_res["ok"] is True
    assert ok_res["overridden"] is False
    assert ok_res["mismatches"] == []

    # Missing path is always fatal even with allow_mismatch=True
    with pytest.raises(ActuatorRefusal) as missing_exc:
        validate_init_adapter_envelope(tmp_path / "does_not_exist", recipe, allow_mismatch=True)
    assert missing_exc.value.code == "refused"

    # Trigger every envelope mismatch field
    bad_cfg = {
        "base_model_name_or_path": "org/other-model",
        "revision": "rev-999",
        "r": 8,
        "lora_alpha": 32.0,
        "target_modules": ["model.layers.0.mlp.experts.0.gate_proj", "model.layers.0.mlp.gate"],
        "target_parameters": ["model.layers.1.block_sparse_moe.experts.down_proj"],
    }
    bad_env = {
        "quantization": "nf4",
        "vocab_size": 2048,
        "chat_template": "org/other-tpl",
        "enable_thinking": False,
        "assistant_only_loss": False,
    }
    bad_dir = _write_adapter_dir(tmp_path, bad_cfg, envelope=bad_env, name="bad_adapter")
    with pytest.raises(ActuatorRefusal) as exc_info:
        validate_init_adapter_envelope(bad_dir, recipe, model_meta=meta)
    assert exc_info.value.code == "init_adapter_envelope_mismatch"
    mismatch_fields = {m["field"] for m in exc_info.value.facts["mismatches"]}
    assert {
        "base_model_name_or_path",
        "revision",
        "quantization",
        "r",
        "lora_alpha",
        "target_modules",
        "target_parameters",
        "vocab_size",
        "chat_template",
        "enable_thinking",
        "assistant_only_loss",
    } <= mismatch_fields

    # Opt-in override succeeds and surfaces all mismatches honestly
    recipe_override = _make_recipe(
        kind="dpo",
        model="org/hybrid-moe@rev-1",
        targets="shared-backbone",
        init_adapter_path=str(bad_dir),
        allow_init_adapter_mismatch=True,
        training_extra={"chat_template": "org/chat-tpl", "enable_thinking": True},
    )
    ov_res = validate_init_adapter_envelope(bad_dir, recipe_override, model_meta=meta)
    assert ov_res["ok"] is True
    assert ov_res["overridden"] is True
    assert len(ov_res["mismatches"]) >= 10


def test_load_init_adapter_and_dpo_reference_policy_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _build_hybrid_moe_model()
    sb_targets = sorted(resolve_shared_backbone_modules(model))
    adp_dir = _write_adapter_dir(
        tmp_path,
        {
            "base_model_name_or_path": "org/hybrid-moe",
            "r": 16,
            "lora_alpha": 16.0,
            "target_modules": sb_targets,
        },
    )

    class _StubPeftModel:
        def __init__(self, base: Any, path: str, is_trainable: bool) -> None:
            self.base = base
            self.config = base.config
            self.loaded: list[tuple[str, str, bool]] = [("default", path, is_trainable)]
            self.active_adapter = "default"
            self.peft_config = {"default": {"path": path}}
            self._params: dict[str, _FakeParam] = {
                "model.layers.0.self_attn.q_proj.lora_A.default.weight": _FakeParam(
                    (16, 64), requires_grad=is_trainable
                )
            }

        @classmethod
        def from_pretrained(
            cls, base: Any, path: str, *, is_trainable: bool = False, config: Any = None
        ) -> _StubPeftModel:
            return cls(base, path, is_trainable)

        def load_adapter(
            self, path: str, *, adapter_name: str, is_trainable: bool = False
        ) -> None:
            self.loaded.append((adapter_name, path, is_trainable))
            self.peft_config[adapter_name] = {"path": path}
            self._params[f"model.layers.0.self_attn.q_proj.lora_A.{adapter_name}.weight"] = (
                _FakeParam((16, 64), requires_grad=True)
            )

        def set_adapter(self, adapter_name: str) -> None:
            self.active_adapter = adapter_name

        def named_parameters(self) -> list[tuple[str, _FakeParam]]:
            return list(self._params.items())

        def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("boom"):
                raise RuntimeError("boom")
            return {"active": self.active_adapter}

        def modules(self) -> list[Any]:
            return [self]

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = _StubPeftModel  # type: ignore[attr-defined]
    fake_peft.LoraConfig = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    from actuator.adapters.trl import appliance, methods

    monkeypatch.setattr(appliance, "experts_held", lambda _m: (0, 0))
    recipe = _make_recipe(kind="dpo", targets="shared-backbone", init_adapter_path=str(adp_dir))

    # 1. load_init_adapter with attach_reference=True loads trainable default + frozen reference
    peft_model, meta = methods.load_init_adapter(
        model, recipe, attach_reference=True, ref_adapter_name="reference"
    )
    assert peft_model.active_adapter == "default"
    assert meta["reference_adapter_attached"] is True
    assert meta["ref_adapter_name"] == "reference"
    params = dict(peft_model.named_parameters())
    assert params["model.layers.0.self_attn.q_proj.lora_A.default.weight"].requires_grad is True
    assert params["model.layers.0.self_attn.q_proj.lora_A.reference.weight"].requires_grad is False

    # 2. InitAdapterRefModelProxy switches to "reference" during forward and restores "default" even on error
    proxy = methods.InitAdapterRefModelProxy(
        peft_model, ref_adapter_name="reference", active_adapter_name="default"
    )
    assert proxy() == {"active": "reference"}
    assert peft_model.active_adapter == "default"
    with pytest.raises(RuntimeError, match="boom"):
        proxy(boom=True)
    assert peft_model.active_adapter == "default"

    # 3. _dpo passes ref_model=None and attach_reference=False (TRL 1.19 auto-clones "ref" from "default")
    @dataclasses.dataclass
    class _StubDPOConfig:
        max_length: int | None = None
        beta: float = 0.1
        output_dir: str = ""

    captured: dict[str, Any] = {}

    class _StubDPOTrainer:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.model = kwargs["model"]
            self.ref_model = kwargs["ref_model"]
            self.args = kwargs["args"]
            # Simulate TRL 1.19 auto-creating a "ref" copy of "default" when ref_model=None
            self.model.peft_config["ref"] = dict(self.model.peft_config["default"])
            self.model._params["model.layers.0.self_attn.q_proj.lora_A.ref.weight"] = (
                _FakeParam((16, 64), requires_grad=True)
            )

    fake_trl = types.ModuleType("trl")
    fake_trl.DPOConfig = _StubDPOConfig  # type: ignore[attr-defined]
    fake_trl.DPOTrainer = _StubDPOTrainer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setattr(appliance, "trainer_arguments", lambda _r, out, _b: {"output_dir": out})
    monkeypatch.setattr(appliance, "has_image_columns", lambda _d: False)

    trainer = appliance._dpo(recipe, model, object(), [], "/tmp/out", 10)
    assert captured["peft_config"] is None
    assert captured["ref_model"] is None
    assert trainer.model.loaded == [("default", str(adp_dir.resolve()), True)]
    assert trainer.actuator_init_adapter["reference_mode"] == "trl_auto_ref_adapter"
    assert trainer.actuator_init_adapter["ref_adapter_name"] == "ref"
    assert (
        dict(trainer.model.named_parameters())[
            "model.layers.0.self_attn.q_proj.lora_A.ref.weight"
        ].requires_grad
        is False
    )

    # 3b. KTO continuation also passes attach_reference=False and ref_model=None
    @dataclasses.dataclass
    class _StubKTOConfig:
        max_length: int | None = None
        beta: float = 0.1
        output_dir: str = ""

    kto_captured: dict[str, Any] = {}

    class _StubKTOTrainer:
        def __init__(self, **kwargs: Any) -> None:
            kto_captured.update(kwargs)
            self.model = kwargs["model"]
            self.ref_model = kwargs["ref_model"]
            self.args = kwargs["args"]
            self.model.peft_config["ref"] = dict(self.model.peft_config["default"])
            self.model._params["model.layers.0.self_attn.q_proj.lora_A.ref.weight"] = (
                _FakeParam((16, 64), requires_grad=True)
            )

    fake_trl.KTOConfig = _StubKTOConfig  # type: ignore[attr-defined]
    fake_trl.KTOTrainer = _StubKTOTrainer  # type: ignore[attr-defined]
    kto_recipe = _make_recipe(
        kind="kto",
        targets="shared-backbone",
        init_adapter_path=str(adp_dir),
        training_extra={"per_device_train_batch_size": 2},
    )

    class _FakeDataset:
        column_names = ["prompt", "completion", "label"]

    kto_trainer = methods.build_method_trainer(
        kto_recipe, model, object(), _FakeDataset(), "/tmp/out", 10
    )
    assert kto_captured["peft_config"] is None
    assert kto_captured["ref_model"] is None
    assert kto_trainer.actuator_init_adapter["reference_mode"] == "trl_auto_ref_adapter"
    assert (
        dict(kto_trainer.model.named_parameters())[
            "model.layers.0.self_attn.q_proj.lora_A.ref.weight"
        ].requires_grad
        is False
    )

    # 4. SDFT/SDPO teacher_model_kind="init_adapter" maps cleanly to frozen EMA (update_rate=0.0)
    # and _seed_init_adapter_ema_teacher copies student weights into shadow_weights and "teacher".
    sdft_rec = _make_recipe(
        kind="self_distill",
        targets="shared-backbone",
        init_adapter_path=str(adp_dir),
        transform_extra={"teacher_model_kind": "init_adapter"},
    )
    eff_rec, eff_common, declared_tmk, ref_mode = methods._prepare_self_distill_init_adapter(
        sdft_rec, {"learning_rate": 1e-5}
    )
    assert declared_tmk == "init_adapter"
    assert eff_rec.transform.teacher_model_kind == "ema"
    assert eff_common["teacher_update_rate"] == 0.0
    assert ref_mode == "frozen_init_adapter_ema"

    class _FakeTensor:
        def __init__(self, val: float) -> None:
            self.val = float(val)

        def detach(self) -> _FakeTensor:
            return self

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.val)

        def copy_(self, other: _FakeTensor) -> None:
            self.val = other.val

    class _FakeEmaModel:
        def __init__(self) -> None:
            self.active_adapter = "default"
            self.adapters = {
                "default": {"q_proj.lora_A": _FakeTensor(3.5)},
                "teacher": {"q_proj.lora_A": _FakeTensor(0.0)},
            }

        def set_adapter(self, name: str) -> None:
            self.active_adapter = name

        def named_parameters(self) -> list[tuple[str, _FakeParam]]:
            return [
                ("q_proj.lora_A.default.weight", _FakeParam((2, 2), requires_grad=True)),
                ("q_proj.lora_A.teacher.weight", _FakeParam((2, 2), requires_grad=True)),
            ]

    ema_model = _FakeEmaModel()
    fake_ema_cb = types.SimpleNamespace(
        model=ema_model,
        accelerator=None,
        teacher_adapter_name="teacher",
        shadow_weights={"q_proj.lora_A": _FakeTensor(0.0)},
        _initialized=True,
        _get_student_state_dict=lambda: ema_model.adapters["default"],
    )
    fake_trainer = types.SimpleNamespace(
        callback_handler=types.SimpleNamespace(callbacks=[fake_ema_cb]),
    )
    fake_trainer.add_callback = lambda cb: fake_trainer.callback_handler.callbacks.append(cb)
    fake_peft.get_peft_model_state_dict = (  # type: ignore[attr-defined]
        lambda m, adapter_name="default": m.adapters[adapter_name]
    )

    def _set_peft_state(m: Any, state: dict[str, Any], adapter_name: str = "teacher") -> None:
        m.adapters[adapter_name] = {k: v.clone() for k, v in state.items()}

    fake_peft.set_peft_model_state_dict = _set_peft_state  # type: ignore[attr-defined]

    seed_cb = methods._seed_init_adapter_ema_teacher(fake_trainer, eff_rec)
    assert seed_cb is not None
    seed_cb.on_train_begin(None, None, None)
    assert seed_cb.seeded is True
    assert fake_ema_cb.shadow_weights["q_proj.lora_A"].val == pytest.approx(3.5)
    assert ema_model.adapters["teacher"]["q_proj.lora_A"].val == pytest.approx(3.5)
    assert ema_model.active_adapter == "default"


# ---------------------------------------------------------------------------
# 3. Decontamination & Trace Hygiene tests (actuator/data/quality.py)
# ---------------------------------------------------------------------------


def test_exclude_datasets_of_decontaminates_task_repo_file_and_text(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval_bench.jsonl"
    eval_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "swe__django-1001",
                        "repo": "https://github.com/django/django.git",
                        "file_path": "django/db/models/query.py",
                        "messages": [{"role": "user", "content": "Fix query bug"}],
                    }
                ),
                json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Exact leaked prompt text"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    harbor_dir = tmp_path / "harbor_eval"
    (harbor_dir / "terminal-task-42").mkdir(parents=True)

    train_rows = [
        {"task_id": "SWE__DJANGO-1001", "text": "row0"},  # task_id hit
        {"repo": "django/django", "text": "row1"},  # repo hit
        {"metadata": {"modified_files": ["./django/db/models/query.py"]}, "text": "row2"},  # file hit
        {"task_id": "terminal-task-42", "text": "row3"},  # harbor dir task_id hit
        {"repo": "scikit-learn/scikit-learn", "text": "row4"},  # explicit repo string hit
        {"messages": [{"role": "user", "content": "Exact leaked prompt text"}]},  # exact_text hit
        {"task_id": "clean-99", "repo": "acme/clean-repo", "file_path": "src/ok.py", "text": "keep"},
    ]
    snapshot = json.dumps(train_rows)
    kept, report = exclude_datasets_of(
        train_rows, [eval_file, harbor_dir, "scikit-learn/scikit-learn"]
    )
    assert json.dumps(train_rows) == snapshot  # input not mutated
    assert len(kept) == 1
    assert kept[0]["task_id"] == "clean-99"
    assert report["excluded_rows"] == 6
    assert report["kept_rows"] == 1
    assert report["excluded_by_reason"]["task_id"] == 2
    assert report["excluded_by_reason"]["repo"] == 2
    assert report["excluded_by_reason"]["file_path"] == 1
    assert report["excluded_by_reason"]["exact_text"] == 1


def test_apply_long_trace_policy_drop_default_and_explicit_truncate() -> None:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "short q"},
                {"role": "assistant", "content": "short a"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "investigate outage"},
                {"role": "tool", "content": "x" * 200},
                {"role": "assistant", "content": "FINAL_ANSWER_42"},
            ]
        },
    ]
    # Default policy is "drop" — never silently truncates final answers.
    dropped_rows, drop_rep = apply_long_trace_policy(rows, 80)
    assert drop_rep["policy"] == "drop"
    assert len(dropped_rows) == 1
    assert drop_rep["dropped_rows"] == 1
    assert drop_rep["truncated_rows"] == 0

    # Explicit truncate drops middle tool turn first, preserving FINAL_ANSWER_42 intact.
    trunc_rows, trunc_rep = apply_long_trace_policy(rows, 80, policy="truncate")
    assert trunc_rep["policy"] == "truncate"
    assert len(trunc_rows) == 2
    assert trunc_rep["truncated_rows"] == 1
    assert trunc_rows[1]["messages"][-1]["content"] == "FINAL_ANSWER_42"

    # Token unit with custom estimator (row 0 = 4 words, row 1 = 5 words)
    tok_rows, tok_rep = apply_long_trace_policy(
        rows, 4, policy="drop", unit="tokens", token_estimator=lambda s: len(s.split())
    )
    assert tok_rep["unit"] == "tokens"
    assert len(tok_rows) == 1

    with pytest.raises(ValueError):
        apply_long_trace_policy(rows, 0)
    with pytest.raises(ValueError):
        apply_long_trace_policy(rows, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_long_trace_policy(rows, 100, policy="invalid")  # type: ignore[arg-type]


def test_augment_entity_renaming_deterministic_bijection_and_verify_fn() -> None:
    rows = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Check auth-service and payments-api.prod.svc.cluster.local logs.",
                },
                {
                    "role": "assistant",
                    "content": "Restarted auth-service; payments-api.prod.svc.cluster.local healthy.",
                },
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Inspect pod-worker-7a9b in ns-prod-east."},
                {"role": "assistant", "content": "Scaled pod-worker-7a9b in ns-prod-east."},
            ]
        },
    ]
    orig_json = json.dumps(rows)
    aug1, rep1 = augment_entity_renaming(rows, seed=42)
    aug2, rep2 = augment_entity_renaming(rows, seed=42)
    aug3, _ = augment_entity_renaming(rows, seed=99)

    assert json.dumps(rows) == orig_json  # never mutates input
    assert aug1 == aug2
    assert aug1 != aug3
    assert rep1["renamed_rows"] == 2
    assert rep1["total_entities_renamed"] == 4
    # Original entities completely replaced and consistent across turns
    m0 = rep1["sample_mappings"][0]["mapping"]
    assert "auth-service" in m0
    assert "payments-api.prod.svc.cluster.local" in m0
    assert m0["auth-service"] != m0["payments-api.prod.svc.cluster.local"]
    assert m0["auth-service"] in aug1[0]["messages"][0]["content"]
    assert m0["auth-service"] in aug1[0]["messages"][1]["content"]
    assert "auth-service" not in aug1[0]["messages"][0]["content"]
    # Structural role keys preserved untouched
    assert aug1[0]["messages"][0]["role"] == "user"

    # Optional verify_fn callback gates rows
    verified_rows, vrep = augment_entity_renaming(
        rows,
        seed=42,
        verify_fn=lambda row, mapping: len(mapping) == 2 and "healthy" in row["messages"][1]["content"],
    )
    assert len(verified_rows) == 1
    assert vrep["verified_passed"] == 1
    assert vrep["verified_rejected"] == 1


# ---------------------------------------------------------------------------
# 4. Additive schema fields tests
# ---------------------------------------------------------------------------


def test_wave1_additive_schema_fields_and_defaults() -> None:
    # Existing defaults unchanged
    b_default = BudgetSection(steps=20)
    assert b_default.max_cost_usd is None
    assert b_default.gpu_hourly_usd is None

    b_cost = BudgetSection(steps=20, max_cost_usd=12.5, gpu_hourly_usd=1.75)
    assert b_cost.max_cost_usd == 12.5
    assert b_cost.gpu_hourly_usd == 1.75
    with pytest.raises(ValidationError):
        BudgetSection(steps=20, max_cost_usd=-1.0)
    with pytest.raises(ValidationError):
        BudgetSection(steps=20, max_cost_usd=True)  # type: ignore[arg-type]

    t_default = TrainingSettings()
    assert t_default.lr_mode == "fixed"
    t_auto = TrainingSettings(lr_mode="auto")
    assert t_auto.lr_mode == "auto"

    # Cartridge transform
    cart = TransformSection(
        kind="cartridge",
        cartridge_tokens=128,
        cartridge_context_path="docs/handbook.md",
    )
    assert cart.cartridge_tokens == 128
    assert cart.cartridge_context_path == "docs/handbook.md"
    cart_rec = ApplianceRecipe(
        model="org/model",
        transform=cart,
        budget=BudgetSection(steps=50),
    )
    assert cart_rec.trainer_settings.lr_mode == "fixed"
    assert "training.learning_rate" in training_defaults("cartridge", lora=False)

    with pytest.raises(ValidationError, match="cartridge"):
        TransformSection(kind="sft", dataset="d.jsonl", cartridge_tokens=128)
    with pytest.raises(ValidationError, match="cartridge"):
        TransformSection(kind="cartridge")

    # Reward loss
    rm_default = TransformSection(kind="reward", dataset="pairs.jsonl")
    assert rm_default.reward_loss == "bradley_terry"
    rm_bce = TransformSection(kind="reward", dataset="pairs.jsonl", reward_loss="bce")
    assert rm_bce.reward_loss == "bce"
    rm_mixed = TransformSection(kind="reward", dataset="pairs.jsonl", reward_loss="mixed")
    assert rm_mixed.reward_loss == "mixed"
    with pytest.raises(ValidationError, match="reward_loss"):
        TransformSection(kind="sft", dataset="d.jsonl", reward_loss="bce")


def test_shared_backbone_peft_suffix_compaction_and_kind_refusals(tmp_path: Path) -> None:
    # shared-backbone refused cleanly for embed, rerank, and es
    for bad_kind, extra in (
        ("embed", None),
        ("rerank", None),
        ("es", {"reward": "verifier:math", "es": {"param_space": "lora"}}),
    ):
        with pytest.raises(ValidationError, match="shared-backbone"):
            _make_recipe(kind=bad_kind, targets="shared-backbone", transform_extra=extra)

    # PEFT 0.22 suffix compaction expands against model_module_names cleanly
    model = _build_hybrid_moe_model()
    sb_targets = sorted(resolve_shared_backbone_modules(model))
    all_linear_names = sorted(
        name
        for name, mod in model.named_modules()
        if name and isinstance(mod, _FakeLinear) and name != "lm_head"
    )
    compacted_suffixes = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "input_mix_proj",
        "block_inject_proj",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "key_proj",
        "value_proj",
        "shared_experts.gate_proj",
        "shared_experts.up_proj",
        "shared_experts.down_proj",
    ]
    adp_dir = _write_adapter_dir(
        tmp_path,
        {
            "base_model_name_or_path": "org/hybrid-moe",
            "r": 16,
            "lora_alpha": 16.0,
            "target_modules": compacted_suffixes,
        },
        name="compacted_stage1",
    )
    recipe = _make_recipe(kind="dpo", targets="shared-backbone", init_adapter_path=str(adp_dir))
    res = validate_init_adapter_envelope(
        adp_dir,
        recipe,
        model_meta={
            "resolved_targets": sb_targets,
            "model_module_names": all_linear_names,
        },
    )
    assert res["ok"] is True
    assert res["mismatches"] == []

    # Bare "gate_proj" suffix expands into routed experts -> MUST fail envelope validation!
    leaky_dir = _write_adapter_dir(
        tmp_path,
        {
            "base_model_name_or_path": "org/hybrid-moe",
            "r": 16,
            "lora_alpha": 16.0,
            "target_modules": ["q_proj", "gate_proj"],
        },
        name="leaky_stage1",
    )
    with pytest.raises(ActuatorRefusal) as leaky_exc:
        validate_init_adapter_envelope(
            leaky_dir,
            recipe,
            model_meta={
                "resolved_targets": sb_targets,
                "model_module_names": all_linear_names,
            },
        )
    assert leaky_exc.value.code == "init_adapter_envelope_mismatch"


def test_exclude_datasets_of_refuses_missing_paths_and_matches_int_ids() -> None:
    rows = [
        {"task_id": 101, "text": "int id row"},
        {"task_id": "202", "text": "str id row"},
        {"task_id": 303, "text": "keep me"},
    ]
    kept, rep = exclude_datasets_of(rows, [{"task_id": "101"}, {"task_id": 202}])
    assert len(kept) == 1
    assert kept[0]["task_id"] == 303
    assert rep["excluded_rows"] == 2

    for bad_path in ("./missing.jsonl", "~/missing.json", "/nonexistent/eval_dir", "data/missing.parquet"):
        with pytest.raises(ActuatorRefusal, match="does not exist"):
            exclude_datasets_of(rows, [bad_path])

    # Dotted 2-segment owner/repo slugs (e.g. "chartjs/Chart.js") enter banned_repos cleanly!
    repo_rows = [
        {"repo": "chartjs/Chart.js", "text": "contaminated dotted repo"},
        {"metadata": {"repository": "https://github.com/chartjs/Chart.js.git"}, "text": "contaminated url"},
        {"repo": "chartjs/other-repo", "text": "keep clean repo"},
    ]
    kept_repos, rep_repos = exclude_datasets_of(repo_rows, ["chartjs/Chart.js"])
    assert len(kept_repos) == 1
    assert kept_repos[0]["repo"] == "chartjs/other-repo"
    assert rep_repos["excluded_rows"] == 2
    assert rep_repos["excluded_by_reason"]["repo"] == 2

    # Repo-relative source file paths like "src/foo/bar.py" are accepted into banned_files cleanly!
    file_rows = [
        {"file_path": "src/foo/bar.py", "text": "hit exact"},
        {"metadata": {"modified_files": ["./src/foo/bar.py"]}, "text": "hit relative"},
        {"file_path": "src/foo/keep.py", "text": "keep me"},
    ]
    kept_files, rep_files = exclude_datasets_of(file_rows, ["src/foo/bar.py"])
    assert len(kept_files) == 1
    assert kept_files[0]["file_path"] == "src/foo/keep.py"
    assert rep_files["excluded_rows"] == 2
    assert rep_files["excluded_by_reason"]["file_path"] == 2


def test_async_grpo_reference_adapter_context() -> None:
    from actuator.adapters.trl.async_grpo import _reference_adapter_context

    class _StubModel:
        def __init__(self, has_ref: bool) -> None:
            self.active_adapter = "default"
            self.peft_config = {"default": {}, **({"reference": {}} if has_ref else {})}
            self.disabled = False

        def set_adapter(self, name: str) -> None:
            self.active_adapter = name

        def disable_adapter(self) -> Any:
            import contextlib

            @contextlib.contextmanager
            def _ctx() -> Any:
                self.disabled = True
                try:
                    yield
                finally:
                    self.disabled = False

            return _ctx()

    # With frozen "reference" adapter attached -> switches to "reference", never disables adapter
    m_ref = _StubModel(has_ref=True)
    with _reference_adapter_context(m_ref):
        assert m_ref.active_adapter == "reference"
        assert m_ref.disabled is False
    assert m_ref.active_adapter == "default"

    # Error inside block still restores "default"
    with pytest.raises(RuntimeError):
        with _reference_adapter_context(m_ref):
            assert m_ref.active_adapter == "reference"
            raise RuntimeError("boom")
    assert m_ref.active_adapter == "default"

    # Without "reference" adapter -> falls back to disable_adapter()
    m_base = _StubModel(has_ref=False)
    with _reference_adapter_context(m_base):
        assert m_base.disabled is True
    assert m_base.disabled is False


def test_harness_grpo_init_adapter_attaches_frozen_reference_and_excludes_from_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SingleGpuHarnessGRPOTrainer & HarnessAsyncGRPOTrainer attach Stage 1 frozen as 'reference'
    when beta > 0, keep 'default' active, and exclude 'reference' from saves."""
    from actuator.adapters.trl import async_grpo, harness_grpo

    adp_dir = tmp_path / "stage1_adapter"
    adp_dir.mkdir()
    (adp_dir / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
    (adp_dir / "adapter_model.safetensors").write_bytes(b"stub")

    class _FakeParam:
        def __init__(self, req_grad: bool = True) -> None:
            self.requires_grad = req_grad

    class _FakePeftModel:
        def __init__(self) -> None:
            self.peft_config: dict[str, dict[str, Any]] = {"default": {"r": 8}}
            self.active_adapter = "default"
            self.active_adapters = ["default"]
            self.load_calls: list[tuple[str, str, bool]] = []
            self.save_calls: list[tuple[str, Any]] = []
            self._params = {
                "base.q_proj.lora_A.default.weight": _FakeParam(True),
                "base.q_proj.lora_A.reference.weight": _FakeParam(True),
            }

        def load_adapter(self, path: str, *, adapter_name: str, is_trainable: bool = True) -> None:
            self.load_calls.append((path, adapter_name, is_trainable))
            self.peft_config[adapter_name] = {"r": 8}
            self.active_adapter = adapter_name
            self.active_adapters = [adapter_name]

        def set_adapter(self, adapter_name: str) -> None:
            self.active_adapter = adapter_name
            self.active_adapters = [adapter_name]

        def named_parameters(self) -> list[tuple[str, _FakeParam]]:
            return list(self._params.items())

        def save_pretrained(self, save_directory: str, selected_adapters: list[str] | None = None) -> None:
            self.save_calls.append((save_directory, selected_adapters))

    import importlib.machinery

    fake_peft_mod = types.ModuleType("peft")
    fake_peft_mod.__spec__ = importlib.machinery.ModuleSpec("peft", None)
    fake_peft_mod.PeftModel = _FakePeftModel  # type: ignore[attr-defined]
    fake_peft_mod.PeftConfig = types.SimpleNamespace(
        from_pretrained=lambda _p: types.SimpleNamespace(r=8, inference_mode=True)
    )  # type: ignore[attr-defined]
    fake_peft_mod.load_peft_weights = lambda _p: {"w": 1}  # type: ignore[attr-defined]
    fake_peft_mod.set_peft_model_state_dict = lambda _m, _w, adapter_name="default": None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", fake_peft_mod)
    monkeypatch.setattr(async_grpo, "is_peft_model", lambda m: isinstance(m, _FakePeftModel))
    fake_accel = types.ModuleType("accelerate")
    fake_accel.__spec__ = importlib.machinery.ModuleSpec("accelerate", None)
    fake_accel_utils = types.ModuleType("accelerate.utils")
    fake_accel_utils.__spec__ = importlib.machinery.ModuleSpec("accelerate.utils", None)
    fake_accel_utils.is_peft_model = lambda m: isinstance(m, _FakePeftModel)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "accelerate", fake_accel)
    monkeypatch.setitem(sys.modules, "accelerate.utils", fake_accel_utils)

    # 1. SingleGpuHarnessGRPOTrainer.__init__ attaches frozen "reference" when beta > 0
    class _DummyBaseTrainer:
        def __init__(self, *, model: Any, args: Any, processing_class: Any) -> None:
            self.model = model
            self.args = args
            self.processing_class = processing_class
            self.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)

    m1 = _FakePeftModel()
    orig_bases = async_grpo.SingleGpuHarnessGRPOTrainer.__bases__
    async_grpo.SingleGpuHarnessGRPOTrainer.__bases__ = (_DummyBaseTrainer,)  # type: ignore[assignment]
    try:
        trainer1 = async_grpo.SingleGpuHarnessGRPOTrainer(
            model=m1,
            args=types.SimpleNamespace(temperature=1.0, epsilon=0.2, max_completion_length=64),
            processing_class=None,
            bridge=object(),
            task_dirs=[tmp_path],
            targets=[types.SimpleNamespace(name="t1")],
            base_model_name="Qwen/Qwen3-0.6B",
            beta=0.04,
            init_adapter_path=str(adp_dir),
        )
    finally:
        async_grpo.SingleGpuHarnessGRPOTrainer.__bases__ = orig_bases  # type: ignore[assignment]

    assert "reference" in m1.peft_config
    assert m1.load_calls == [(str(adp_dir.resolve()), "reference", False)]
    assert m1.active_adapter == "default"
    assert m1._params["base.q_proj.lora_A.reference.weight"].requires_grad is False
    assert m1._params["base.q_proj.lora_A.default.weight"].requires_grad is True
    trainer1._save_lora_dir(tmp_path / "lora_sync_out")
    assert m1.save_calls[-1][1] == ["default"]

    # 2. HarnessAsyncGRPOTrainer loads init_adapter_path into "default" without dead reference proxy
    m2 = _FakePeftModel()
    loaded_state_calls: list[str] = []
    fake_peft_mod.set_peft_model_state_dict = (  # type: ignore[attr-defined]
        lambda _m, _w, adapter_name="default": loaded_state_calls.append(adapter_name)
    )

    class _FakeTRLAsyncGRPO:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model = m2
            self.args = types.SimpleNamespace(beta=0.05)
            self.beta = 0.05
            self.ref_model = None
            self._adapter_name = "default"
            self._lora_sync = False
            self.rollout_worker = None
            self.temperature = 1.0
            self.aux_loss_enabled = False
            self.accelerator = types.SimpleNamespace(
                is_main_process=True,
                unwrap_model=lambda m: m,
            )

    fake_trl_mod = types.ModuleType("trl.experimental.async_grpo.async_grpo_trainer")
    fake_trl_mod.AsyncGRPOTrainer = _FakeTRLAsyncGRPO  # type: ignore[attr-defined]
    fake_trl_exp = types.ModuleType("trl.experimental")
    fake_trl_ag = types.ModuleType("trl.experimental.async_grpo")
    fake_trl_root = types.ModuleType("trl")
    fake_trl_utils = types.ModuleType("trl.models.utils")
    fake_trl_utils.is_peft_model = lambda m: isinstance(m, _FakePeftModel)  # type: ignore[attr-defined]
    fake_trl_models = types.ModuleType("trl.models")
    monkeypatch.setitem(sys.modules, "trl", fake_trl_root)
    monkeypatch.setitem(sys.modules, "trl.experimental", fake_trl_exp)
    monkeypatch.setitem(sys.modules, "trl.experimental.async_grpo", fake_trl_ag)
    monkeypatch.setitem(sys.modules, "trl.experimental.async_grpo.async_grpo_trainer", fake_trl_mod)
    monkeypatch.setitem(sys.modules, "trl.models", fake_trl_models)
    monkeypatch.setitem(sys.modules, "trl.models.utils", fake_trl_utils)
    monkeypatch.setattr(harness_grpo, "_TRAINER_CLASS_CACHE", None)

    cls = harness_grpo.get_harness_async_grpo_trainer_class()
    trainer2 = cls(init_adapter_path=str(adp_dir))
    assert loaded_state_calls == ["default"]
    assert m2.load_calls == []
    assert trainer2.ref_model is None
    monkeypatch.setattr(harness_grpo, "_TRAINER_CLASS_CACHE", None)
