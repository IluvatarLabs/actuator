"""Unit tests for adaptive activation-checkpointing skip in ``fastpath.checkpoint``.

PyTorch is imported lazily inside torch-dependent tests (via ``pytest.importorskip("torch")``) so
collecting this module keeps ``tests/`` zero-torch clean for CI fast-tier and security tests.
"""

from __future__ import annotations

import copy
import functools
import json
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.adapters.trl import readback
from actuator.adapters.trl.fastpath import _checkpoint_skip_context
from actuator.recipes.schema import ApplianceRecipe


def _load_torch_and_checkpoint() -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    from actuator.adapters.trl.fastpath import checkpoint

    if not checkpoint._REPLACED:
        checkpoint._REPLACED[:] = [torch.utils.checkpoint.checkpoint]
    return torch, checkpoint


def _make_toy_stack(
    torch: Any,
    checkpoint: Any,
    *,
    num_layers: int = 4,
    hidden: int = 16,
    inter: int = 32,
    dropout: float = 0.0,
    config: Any = None,
) -> Any:
    nn = torch.nn

    class _ToyDecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden)
            self.attn_proj = nn.Linear(hidden, hidden)
            self.drop1 = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(hidden)
            self.gate = nn.Linear(hidden, inter, bias=False)
            self.up = nn.Linear(hidden, inter, bias=False)
            self.down = nn.Linear(inter, hidden, bias=False)
            self.drop2 = nn.Dropout(dropout)
            self.gradient_checkpointing = True

        def _body(self, hidden_states: Any) -> Any:
            h = hidden_states + self.drop1(self.attn_proj(self.norm1(hidden_states)))
            n = self.norm2(h)
            mlp = self.down(torch.nn.functional.silu(self.gate(n)) * self.up(n))
            return h + self.drop2(mlp)

        def forward(self, hidden_states: Any) -> Any:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                return checkpoint.checkpoint(
                    functools.partial(self._body),
                    hidden_states,
                    preserve_rng_state=True,
                )
            return self._body(hidden_states)

    class _ToyStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config or SimpleNamespace(
                hidden_size=hidden,
                intermediate_size=inter,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=hidden // 2,
                _attn_implementation="sdpa",
            )
            self.layers = nn.ModuleList([_ToyDecoderLayer() for _ in range(num_layers)])
            self.head = nn.Linear(hidden, hidden)

        def forward(self, x: Any) -> Any:
            h = x
            for layer in self.layers:
                h = layer(h)
            return self.head(h)

    return _ToyStack()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACTUATOR_GC_KEEP_LAYERS", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)


def _huge_vram(_dev: Any) -> tuple[int, int]:
    return (80 * 1024**3, 96 * 1024**3)


# ---------------------------------------------------------------------------
# 1. Zero-torch schema & context tests (always run even without PyTorch)
# ---------------------------------------------------------------------------


def test_schema_engine_args_checkpoint_skip_validation() -> None:
    base_doc = {
        "model": "Qwen/Qwen3-0.6B",
        "transform": {"kind": "sft", "dataset": "example:tiny-sft"},
        "training": {"engine": "actuator"},
        "budget": {"steps": 10},
    }
    for valid in ("auto", "max", False, True, 0, 16):
        recipe = ApplianceRecipe.model_validate(
            {**base_doc, "engine_args": {"checkpoint_skip_layers": valid}}
        )
        assert recipe.engine_args["checkpoint_skip_layers"] == valid

    for invalid in (-1, -5, "sometimes", 2.5, ["auto"]):
        with pytest.raises(ValueError, match="checkpoint_skip_layers"):
            ApplianceRecipe.model_validate(
                {**base_doc, "engine_args": {"checkpoint_skip_layers": invalid}}
            )


def test_checkpoint_skip_context_vllm_modes() -> None:
    trainer_coloc = SimpleNamespace(
        accelerator=SimpleNamespace(num_processes=1),
        args=SimpleNamespace(use_vllm=True, vllm_mode="colocate", max_length=2048),
    )
    recipe_coloc = SimpleNamespace(
        engine_args={"checkpoint_skip_layers": "auto"},
        trainer_settings=SimpleNamespace(use_vllm=True, vllm_mode="colocate", max_length=2048),
    )
    ctx_coloc = _checkpoint_skip_context(trainer_coloc, recipe_coloc)
    assert ctx_coloc["vllm_colocate"] is True

    trainer_server = SimpleNamespace(
        accelerator=SimpleNamespace(num_processes=1),
        args=SimpleNamespace(use_vllm=True, vllm_mode="server", max_length=2048),
    )
    recipe_server = SimpleNamespace(
        engine_args={"checkpoint_skip_layers": 6},
        trainer_settings=SimpleNamespace(use_vllm=True, vllm_mode="server", max_length=2048),
    )
    ctx_server = _checkpoint_skip_context(trainer_server, recipe_server)
    assert ctx_server["vllm_colocate"] is False
    assert ctx_server["checkpoint_skip_layers"] == 6


# ---------------------------------------------------------------------------
# 2. Budget & per-layer estimation across 8 GB / 24 GB / 96 GB tiers
# ---------------------------------------------------------------------------


def test_budget_tiers_8gb_24gb_96gb() -> None:
    """8 GB tight VRAM keeps 0 layers, 24 GB keeps partial layers, 96 GB keeps all layers."""
    _, checkpoint = _load_torch_and_checkpoint()
    qwen3_4b_cfg = SimpleNamespace(
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        _attn_implementation="actuator",
    )
    bpt, heads, is_eager = checkpoint.estimate_layer_bytes_per_token(qwen3_4b_cfg, dtype_bytes=2)
    assert heads == 32
    assert is_eager is False
    per_layer_4k = bpt * 4096
    assert 400 * 1024**2 < per_layer_4k < 1024**3  # ~690 MiB/layer with 1.5x safety multiplier

    gib = 1024**3
    # Tight 8 GB GPU (~2.0 GiB free, 0.8 GiB transient peak) -> k == 0
    budget_8, reserve_8, k_8 = checkpoint.compute_skip_budget_and_k(
        usable_bytes=int(2.0 * gib),
        total_bytes=8 * gib,
        per_layer_bytes=per_layer_4k,
        total_layers=36,
        transient_peak_bytes=int(0.8 * gib),
        optimizer_reserve_bytes=int(0.2 * gib),
    )
    assert reserve_8 == 1 * gib + int(0.8 * gib) + int(0.2 * gib)
    assert budget_8 == 0
    assert k_8 == 0

    # Medium 24 GB RTX 3090 (~23.7 GiB total -> 2 GiB margin, ~16 GiB usable) -> partial k
    budget_24, reserve_24, k_24 = checkpoint.compute_skip_budget_and_k(
        usable_bytes=int(16.0 * gib),
        total_bytes=int(23.7 * gib),
        per_layer_bytes=per_layer_4k,
        total_layers=36,
        transient_peak_bytes=int(1.5 * gib),
        optimizer_reserve_bytes=int(0.4 * gib),
    )
    assert reserve_24 == 2 * gib + int(1.5 * gib) + int(0.4 * gib)
    assert budget_24 > 0
    assert 0 < k_24 < 36

    # Huge 96 GB RTX PRO 6000 (~86 GiB usable) -> all 36 layers skipped
    budget_96, _, k_96 = checkpoint.compute_skip_budget_and_k(
        usable_bytes=86 * gib,
        total_bytes=96 * gib,
        per_layer_bytes=per_layer_4k,
        total_layers=36,
        transient_peak_bytes=3 * gib,
        optimizer_reserve_bytes=int(0.4 * gib),
    )
    assert budget_96 > 45 * gib
    assert k_96 == 36


def test_eager_attention_and_moe_estimation() -> None:
    _, checkpoint = _load_torch_and_checkpoint()
    eager_cfg = SimpleNamespace(
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=64,
        _attn_implementation="eager",
    )
    _, _, is_eager = checkpoint.estimate_layer_bytes_per_token(eager_cfg)
    assert is_eager is True

    moe_cfg = SimpleNamespace(
        hidden_size=2048,
        num_local_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=1408,
        shared_expert_intermediate_size=1408,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        _attn_implementation="sdpa",
    )
    dense_equiv = SimpleNamespace(
        hidden_size=2048,
        intermediate_size=1408 * 4 + 1408,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        _attn_implementation="sdpa",
    )
    bpt_moe, _, _ = checkpoint.estimate_layer_bytes_per_token(moe_cfg)
    bpt_dense, _, _ = checkpoint.estimate_layer_bytes_per_token(dense_equiv)
    assert bpt_moe == pytest.approx(bpt_dense)


# ---------------------------------------------------------------------------
# 3. Automatic safe opt-outs & env/config resolution
# ---------------------------------------------------------------------------


def test_automatic_safe_opt_outs(monkeypatch: pytest.MonkeyPatch) -> None:
    torch, checkpoint = _load_torch_and_checkpoint()
    model = _make_toy_stack(torch, checkpoint, num_layers=4)
    layers = list(model.layers)

    # 1) Explicit world_size > 1
    p_dist = checkpoint.register(
        layers, model=model, skip_layers="auto", world_size=2, mem_info_fn=_huge_vram
    )
    assert p_dist is not None
    assert p_dist.kept_layers == 0
    assert p_dist.mode == "off"
    assert p_dist.why_off and "distributed" in p_dist.why_off

    # 2) WORLD_SIZE env var > 1
    monkeypatch.setenv("WORLD_SIZE", "4")
    p_env_ws = checkpoint.register(
        layers, model=model, skip_layers=2, world_size=1, mem_info_fn=_huge_vram
    )
    assert p_env_ws is not None
    assert p_env_ws.kept_layers == 0
    assert p_env_ws.mode == "off"
    monkeypatch.delenv("WORLD_SIZE")

    # 3) vllm_mode == "colocate"
    p_vllm = checkpoint.register(
        layers, model=model, skip_layers="auto", vllm_colocate=True, mem_info_fn=_huge_vram
    )
    assert p_vllm is not None
    assert p_vllm.kept_layers == 0
    assert p_vllm.mode == "off"
    assert p_vllm.why_off and "colocate" in p_vllm.why_off

    # 4) Explicit checkpoint_skip_layers = 0 / False
    for disabled in (0, False):
        p_off = checkpoint.register(
            layers, model=model, skip_layers=disabled, mem_info_fn=_huge_vram
        )
        assert p_off is not None
        assert p_off.kept_layers == 0
        assert p_off.mode == "off"
        assert p_off.why_off is not None

    # 5) Non-CUDA device without mock/override
    p_cpu = checkpoint.register(layers, model=model, skip_layers="auto")
    assert p_cpu is not None
    assert p_cpu.kept_layers == 0
    assert p_cpu.mode == "off"
    assert p_cpu.why_off and "non-CUDA" in p_cpu.why_off

    # 6) KV-sharing layers skipped at registration
    kv_model = _make_toy_stack(torch, checkpoint, num_layers=2)
    kv_model.layers[1].is_kv_shared_layer = True
    assert checkpoint.register(list(kv_model.layers), model=kv_model, mem_info_fn=_huge_vram) is None


def test_env_var_override_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    _, checkpoint = _load_torch_and_checkpoint()
    monkeypatch.setenv("ACTUATOR_GC_KEEP_LAYERS", "0")
    mode, fixed_k, why = checkpoint.resolve_skip_setting("auto")
    assert (mode, fixed_k) == ("off", 0)
    assert why and "ACTUATOR_GC_KEEP_LAYERS" in why

    monkeypatch.setenv("ACTUATOR_GC_KEEP_LAYERS", "12")
    assert checkpoint.resolve_skip_setting(0) == ("fixed", 12, None)

    monkeypatch.setenv("ACTUATOR_GC_KEEP_LAYERS", "max")
    assert checkpoint.resolve_skip_setting(False) == ("fixed", -1, None)

    monkeypatch.delenv("ACTUATOR_GC_KEEP_LAYERS")
    assert checkpoint.resolve_skip_setting("auto") == ("auto", 0, None)
    assert checkpoint.resolve_skip_setting(True) == ("auto", 0, None)
    assert checkpoint.resolve_skip_setting(False)[0] == "off"
    assert checkpoint.resolve_skip_setting(0)[0] == "off"
    assert checkpoint.resolve_skip_setting(8) == ("fixed", 8, None)


# ---------------------------------------------------------------------------
# 4. Auto calibration, last-k selection, and dynamic token-spike / VRAM fallback
# ---------------------------------------------------------------------------


def test_auto_warmup_last_k_and_dynamic_spike_fallback() -> None:
    """Warmup mb1 checkpoints all layers; mb2 skips the LAST k layers; spike mb3 falls back."""
    torch, checkpoint = _load_torch_and_checkpoint()
    big_cfg = SimpleNamespace(
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        _attn_implementation="sdpa",
    )
    model = _make_toy_stack(torch, checkpoint, num_layers=6, hidden=16, inter=32, config=big_cfg)
    layers = list(model.layers)

    gib = 1024**3
    # At 1024 tokens in float32 (4 bytes/elem -> 2x bf16 = ~345.4 MiB/layer for Qwen3-4B config).
    # Give 4.0 GiB usable on a 24 GiB card -> margin=2.0 GiB -> headroom=2.0 GiB
    # -> budget = 1.30 GiB = 1331.2 MiB -> floor(1331.2 / 345.4) = 3 layers (last 3: indices 3, 4, 5)!
    vram_state = {"usable": int(4.0 * gib), "total": 24 * gib}

    def mem_fn(_dev: Any) -> tuple[int, int]:
        return (vram_state["usable"], vram_state["total"])

    planner = checkpoint.register(layers, model=model, skip_layers="auto", mem_info_fn=mem_fn)
    assert planner is not None
    assert planner.mode == "auto"

    seen_forwarding: list[list[int]] = []

    def _record_hook(idx: int) -> Any:
        def _hook(_mod: Any, _inp: Any) -> None:
            if checkpoint.forwarding():
                seen_forwarding[-1].append(idx)

        return _hook

    handles = [
        layer.norm1.register_forward_pre_hook(_record_hook(i)) for i, layer in enumerate(layers)
    ]

    def run_step(seq_len: int) -> tuple[int, int]:
        seen_forwarding.append([])
        before = checkpoint.counts()
        x = torch.randn(1, seq_len, 16, requires_grad=True)
        model.zero_grad(set_to_none=True)
        out = model(x)
        out.sum().backward()
        after = checkpoint.counts()
        return (
            after["replayed"] - before["replayed"],
            after["skipped_replays"] - before["skipped_replays"],
        )

    try:
        # Step 1 (warmup): ALL 6 layers checkpointed & replayed, 0 skipped.
        replayed_1, skipped_1 = run_step(seq_len=1024)
        assert replayed_1 == 6
        assert skipped_1 == 0
        assert seen_forwarding[-1] == [0, 1, 2, 3, 4, 5]
        assert planner.kept_layers == 0  # not calibrated until micro-batch 2 starts

        # Step 2 (calibrated): LAST 3 layers (indices 3, 4, 5) skip checkpointing!
        replayed_2, skipped_2 = run_step(seq_len=1024)
        assert planner.kept_layers == 3
        assert planner._current_keep_from == 3  # layers 3, 4, 5 skipped; 0, 1, 2 checkpointed
        assert seen_forwarding[-1] == [0, 1, 2]
        assert replayed_2 == 3
        assert skipped_2 == 3
        assert planner.dynamic_fallbacks == 0

        # Step 3 (4x sequence-length spike -> 4096 tokens, ~1.35 GiB/layer > 1.30 GiB budget):
        # Dynamic token guard MUST immediately drop k_eff to 0 for this spike!
        replayed_3, skipped_3 = run_step(seq_len=4096)
        assert replayed_3 == 6
        assert skipped_3 == 0
        assert seen_forwarding[-1] == [0, 1, 2, 3, 4, 5]
        assert planner.dynamic_fallbacks == 1

        # Step 4 (returns to normal 1024 tokens): resumes skipping last 3 layers!
        replayed_4, skipped_4 = run_step(seq_len=1024)
        assert replayed_4 == 3
        assert skipped_4 == 3
        assert seen_forwarding[-1] == [0, 1, 2]
        assert planner.dynamic_fallbacks == 1

        # Step 5 (live VRAM drops below 2 GiB reserve margin): immediately falls back to 0!
        vram_state["usable"] = int(1.5 * gib)
        replayed_5, skipped_5 = run_step(seq_len=1024)
        assert replayed_5 == 6
        assert skipped_5 == 0
        assert seen_forwarding[-1] == [0, 1, 2, 3, 4, 5]
        assert planner.dynamic_fallbacks == 2
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# 5. Exact numerical + gradient equivalence (0 vs 2 vs 4 skipped layers, with dropout!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dropout", [0.0, 0.15])
def test_exact_numerical_and_gradient_equivalence(dropout: float) -> None:
    """Loss and every parameter .grad match across checkpoint_skip_layers=0, 2, 4 (even with dropout)."""
    torch, checkpoint = _load_torch_and_checkpoint()
    torch.manual_seed(42)
    base_model = _make_toy_stack(torch, checkpoint, num_layers=4, hidden=16, inter=32, dropout=dropout)
    x_data = torch.randn(2, 12, 16)
    target = torch.randn(2, 12, 16)

    results: dict[int, tuple[Any, dict[str, Any]]] = {}
    for k in (0, 2, 4):
        model = copy.deepcopy(base_model)
        model.train()
        planner = checkpoint.register(
            list(model.layers),
            model=model,
            skip_layers=k,
            allow_non_cuda=True,
        )
        assert planner is not None
        assert planner.kept_layers == k

        before = checkpoint.counts()
        torch.manual_seed(2026)
        x = x_data.clone().requires_grad_(True)
        out = model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        loss.backward()
        after = checkpoint.counts()

        assert after["replayed"] - before["replayed"] == 4 - k
        assert after["skipped_replays"] - before["skipped_replays"] == k

        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
        grads["__input__"] = x.grad.detach().clone()
        results[k] = (loss.detach().clone(), grads)

    loss_0, grads_0 = results[0]
    for k in (2, 4):
        loss_k, grads_k = results[k]
        assert torch.allclose(loss_k, loss_0, atol=1e-6, rtol=1e-5), f"loss mismatch for k={k}"
        for name, g0 in grads_0.items():
            gk = grads_k[name]
            assert torch.allclose(gk, g0, atol=1e-6, rtol=1e-5), (
                f"grad mismatch on {name} for k={k}: max_diff={(gk - g0).abs().max().item()}"
            )


def test_multi_step_auto_vs_full_checkpoint_equivalence() -> None:
    """Multi-step AdamW updates match identically between full checkpointing and auto skip."""
    torch, checkpoint = _load_torch_and_checkpoint()
    torch.manual_seed(7)
    base_model = _make_toy_stack(torch, checkpoint, num_layers=4, hidden=16, inter=32, dropout=0.1)
    batches = [(torch.randn(2, 8, 16), torch.randn(2, 8, 16)) for _ in range(3)]

    final_params: dict[str, dict[str, Any]] = {}
    for label, setting in (("full", 0), ("auto", "auto")):
        model = copy.deepcopy(base_model)
        model.train()
        planner = checkpoint.register(
            list(model.layers),
            model=model,
            skip_layers=setting,
            mem_info_fn=_huge_vram,
        )
        assert planner is not None
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        torch.manual_seed(999)
        for x_b, y_b in batches:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x_b.clone().requires_grad_(True)), y_b)
            loss.backward()
            opt.step()
        if label == "auto":
            assert planner.kept_layers == 4
            assert planner.skipped_replays == 8  # step 1 warmup (0), steps 2 & 3 skip all 4
        final_params[label] = {n: p.detach().clone() for n, p in model.named_parameters()}

    for name, p_full in final_params["full"].items():
        assert torch.allclose(final_params["auto"][name], p_full, atol=1e-6, rtol=1e-5), (
            f"parameter drift after 3 steps on {name}"
        )


# ---------------------------------------------------------------------------
# 6. Telemetry readback surviving clear_staging
# ---------------------------------------------------------------------------


def test_telemetry_counts_and_readback_survive_clear_staging() -> None:
    torch, checkpoint = _load_torch_and_checkpoint()
    model = _make_toy_stack(torch, checkpoint, num_layers=4)
    start_counts = dict(checkpoint.counts())
    planner = checkpoint.register(
        list(model.layers),
        model=model,
        skip_layers=3,
        allow_non_cuda=True,
    )
    assert planner is not None
    x = torch.randn(1, 8, 16, requires_grad=True)
    model(x).sum().backward()

    # Simulate step.py finally-block cleanup before readback runs.
    checkpoint.clear_staging()

    c = checkpoint.counts()
    for key in ("kept_layers", "total_layers", "skipped_replays", "budget_mib", "why_off"):
        assert key in c
    assert c["kept_layers"] == 3
    assert c["total_layers"] == 4
    assert c["why_off"] is None

    fake_trainer = SimpleNamespace(
        model=model,
        actuator_checkpoint_counts=start_counts,
        actuator_fast_path={
            "fused_lora": {"active": False, "modules": 0, "why_not": "test"},
            "fast_attention": {"active": False, "modules": 0, "why_not": "test"},
            "fast_qsa": {"active": False, "modules": 0, "why_not": "test"},
            "fused_nf4": {"active": False, "modules": 0, "why_not": "test"},
            "fused_norm": {"active": False, "modules": 0, "why_not": "test"},
            "fused_loss": {"active": False, "modules": 0, "why_not": "test"},
            "compile_layers": {
                "active": True,
                "modules": 4,
                "why_not": None,
                "checkpoint_skip": planner.summary(),
            },
            "lean_step": {"active": False, "modules": 0, "why_not": "test"},
        },
    )
    fp = readback._fast_path(fake_trainer)
    ckpt = fp["compile_layers"]["checkpoint"]
    assert ckpt["kept_layers"] == 3
    assert ckpt["total_layers"] == 4
    assert ckpt["skipped_replays"] == 3
    assert ckpt["replayed"] == 1
    assert ckpt["why_off"] is None
    json.dumps(fp)  # must remain strictly JSON-serializable for receipt.json


def test_vram_pressure_fallback_persists_across_unchecked_forwards(monkeypatch) -> None:
    """After a periodic memory check drops k_live < kept_layers, subsequent unchecked
    steady-state forwards must reuse the lowered approved count instead of snapping back to K."""
    torch, checkpoint = _load_torch_and_checkpoint()
    model = _make_toy_stack(torch, checkpoint, num_layers=6)
    gib = 1024**3
    total = 24 * gib
    avail = [18 * gib]

    # Patch _cuda_usable_and_total (leaving _mem_info_fn=None) so periodic checks obey
    # _PERIODIC_CHECK_INTERVAL rather than firing on every forward.
    monkeypatch.setattr(checkpoint, "_cuda_usable_and_total", lambda _dev: (avail[0], total))
    planner = checkpoint.register(
        list(model.layers),
        model=model,
        skip_layers="auto",
        allow_non_cuda=True,
    )
    assert planner is not None
    x = torch.randn(1, 8, 16, requires_grad=True)

    # Step 1: warmup backward completes -> Step 2 calibrates kept_layers = 6.
    model(x).sum().backward()
    model(x).sum().backward()
    assert planner.kept_layers == 6
    assert planner._approved_kept_layers == 6

    # Simulate external GPU memory pressure before the next periodic check.
    avail[0] = 1 * gib  # below 2.5 GiB reserve -> forces k_live = 0
    interval = checkpoint._PERIODIC_CHECK_INTERVAL
    planner._forward_count = interval - 1  # next forward hits periodic check
    model(x).sum().backward()
    assert planner._approved_kept_layers == 0
    assert planner._current_keep_from == 6
    assert planner.dynamic_fallbacks == 1

    # Next forward is unchecked (not at _PERIODIC_CHECK_INTERVAL) — must stay at 0, not snap to 6!
    skipped_before = planner.skipped_replays
    model(x).sum().backward()
    assert planner._approved_kept_layers == 0
    assert planner._current_keep_from == 6
    assert planner.skipped_replays == skipped_before

    # When memory frees up AND a fresh periodic check runs, recovery up to kept_layers is allowed.
    avail[0] = 18 * gib
    planner._forward_count = interval - 1
    model(x).sum().backward()
    assert planner._approved_kept_layers == 6
    assert planner._current_keep_from == 0
    assert planner.skipped_replays == skipped_before + 6

    # Above-reserve pressure observed during a sequence spike must ALSO lower steady-state
    # approval so the next unchecked normal-length forward does not snap back to stale 6.
    planner._calibrated_per_layer_bytes = 512 * (1024**2)  # 512 MiB/layer
    avail[0] = int(4.0 * gib)  # above 2.5 GiB reserve, budget ~0.75 * 1.5 GiB = 1.125 GiB -> k_live = 2
    x_spike = torch.randn(1, 16, 16, requires_grad=True)
    model(x_spike).sum().backward()
    assert 0 < planner._approved_kept_layers < 6
    approved_after_spike = planner._approved_kept_layers

    # Next unchecked normal-length forward must keep approved_after_spike (not snap to 6).
    skipped_mid = planner.skipped_replays
    model(x).sum().backward()
    assert planner._approved_kept_layers == approved_after_spike
    assert planner._current_keep_from == 6 - approved_after_spike
    assert planner.skipped_replays == skipped_mid + approved_after_spike
