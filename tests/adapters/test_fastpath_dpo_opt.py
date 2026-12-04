"""Unit tests for DPO fastpath optimizations and fast in-process evaluation.

Verifies:
1. ``_Walks`` cached PEFT adapter toggling matches ``PeftModel.disable_adapter()`` bit-for-bit,
   restores state on exceptions, invalidates on module registration, and falls back on irregular
   adapter states.
2. ``_LeanDPO`` installs on ``DPOTrainer`` with ``metrics_read_at_log=True``, passes
   ``compute_entropy=False`` on reference forwards when fused DPO is active, defers all DPO
   metrics until ``log()``, and matches TRL's metric definitions exactly.
3. ``attention._plan`` honors host-computed ``_HOST_RIGHT_PADDED`` without GPU syncs, routes
   right-padded eval NLL (``use_cache=False``, no KV cache) to causal attention, and never
   rewrites left-padded or cached generation inputs.
4. ``measure._fused_completion_nll`` length-sorts multi-batch rows and restores exact order while
   compacting only scored completion tokens before the output-head projection; ``_heldout``
   combines DPO chosen+rejected into one pass and batches ``<=5`` greedy examples into one decode
   call; ``_eval_context`` releases unused CUDA cache on exit.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from actuator.adapters.trl import measure  # noqa: E402
from actuator.adapters.trl.fastpath import attention, step  # noqa: E402


def _tiny_peft_gpt2():
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=32,
        n_positions=32,
        n_embd=16,
        n_layer=2,
        n_head=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    base = transformers.GPT2LMHeadModel(cfg)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["c_attn"],
        fan_in_fan_out=True,
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.25)
    model.eval()
    return model


def test_fast_disable_adapters_matches_peft_and_restores_on_error() -> None:
    model = _tiny_peft_gpt2()
    step._count_registrations()
    walks = step._Walks()

    assert walks.can_fast_disable_adapters(model) is True
    assert len(walks.adapters_of(model)) == 2

    ids = torch.tensor([[3, 5, 7, 9]])
    with torch.no_grad():
        active_logits = model(input_ids=ids).logits
        with model.disable_adapter():
            peft_disabled_logits = model(input_ids=ids).logits
        with walks.fast_disable_adapters(model):
            assert model._adapters_disabled is True
            assert all(layer.disable_adapters for layer in walks.adapters_of(model))
            fast_disabled_logits = model(input_ids=ids).logits

    assert model._adapters_disabled is False
    assert all(not layer.disable_adapters for layer in walks.adapters_of(model))
    torch.testing.assert_close(fast_disabled_logits, peft_disabled_logits, rtol=0, atol=0)
    assert not torch.allclose(active_logits, fast_disabled_logits)

    # Restores state cleanly if an exception interrupts the reference pass.
    with pytest.raises(RuntimeError, match="boom"):
        with walks.fast_disable_adapters(model):
            assert model._adapters_disabled is True
            raise RuntimeError("boom")
    assert model._adapters_disabled is False
    assert all(not layer.disable_adapters for layer in walks.adapters_of(model))

    # Irregular adapter state (one layer manually disabled) refuses the fast path cleanly.
    walks.adapters_of(model)[0]._disable_adapters = True
    try:
        assert walks.can_fast_disable_adapters(model) is False
    finally:
        walks.adapters_of(model)[0]._disable_adapters = False
    assert walks.can_fast_disable_adapters(model) is True


def test_lean_dpo_defers_metrics_and_skips_ref_entropy() -> None:
    trl = pytest.importorskip("trl")
    model = _tiny_peft_gpt2()
    model.train()

    # Construct a minimal DPOTrainer instance without triggering full Trainer.__init__ dataset prep.
    trainer = object.__new__(trl.DPOTrainer)
    trainer.model = model
    trainer.ref_model = None
    trainer.args = SimpleNamespace(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer.beta = 0.1
    trainer.ld_alpha = None
    trainer.use_liger_kernel = True
    trainer.use_weighting = False
    trainer.f_divergence_type = "reverse_kl"
    trainer.precompute_ref_logps = False
    trainer.loss_types = ["sigmoid"]
    trainer.loss_weights = [1.0]
    trainer.label_smoothing = 0.0
    trainer.aux_loss_enabled = False
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer._total_train_tokens = 0
    trainer._tp_size = 1
    trainer.is_fsdp_enabled = False
    trainer.accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        unwrap_model=lambda m, **_: m,
        gather=lambda t: t,
        gather_for_metrics=lambda t: t,
    )

    report = step.install(trainer)
    assert report["active"] is True
    assert report["metrics_read_at_log"] is True
    assert isinstance(trainer, step._LeanDPO)

    calls: list[dict[str, Any]] = []
    trainer._actuator_fused_dpo = True

    def fake_get_logps(
        m: Any,
        model_kwargs: Any,
        input_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        *,
        compute_entropy: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Any]:
        disabled = bool(getattr(m, "_adapters_disabled", False))
        calls.append({"grad": torch.is_grad_enabled(), "disabled": disabled, "entropy": compute_entropy})
        shift_mask = completion_mask[:, 1:].float()
        if disabled:
            logps = -2.0 * shift_mask
            ent = None if not compute_entropy else 0.5 * shift_mask
        else:
            # Make chosen (row 0) higher log-prob than rejected (row 1) with grad.
            base = torch.tensor([[-1.0], [-3.0]], requires_grad=True)
            logps = base * shift_mask
            ent = 0.75 * shift_mask
        return logps, ent, SimpleNamespace(aux_loss=None)

    trainer._get_per_token_logps_and_entropies = fake_get_logps

    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [1, 2, 3, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        "completion_mask": torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]]),
    }

    loss_val = trainer._compute_loss(model, inputs)
    assert loss_val.requires_grad
    assert len(calls) == 2
    assert calls[0] == {"grad": True, "disabled": False, "entropy": True}
    assert calls[1] == {"grad": False, "disabled": True, "entropy": False}
    assert model._adapters_disabled is False

    # Metrics stay deferred on device until _actuator_read_metrics() / log().
    assert trainer._total_train_tokens == 0
    assert len(trainer._actuator_lean_step.pending) == 1
    assert not trainer._metrics["train"]

    trainer._actuator_read_metrics()
    assert not trainer._actuator_lean_step.pending
    assert trainer._total_train_tokens == 7
    assert trainer._metrics["train"]["num_tokens"] == [7]
    assert trainer._metrics["train"]["entropy"] == [pytest.approx(0.75)]
    assert trainer._metrics["train"]["rewards/accuracies"] == [pytest.approx(1.0)]
    # chosen_logratios = (-2) - (-4) = +2 -> reward +0.2; rejected = (-3) - (-2) = -1 -> reward -0.1
    assert trainer._metrics["train"]["rewards/chosen"] == [pytest.approx(0.2)]
    assert trainer._metrics["train"]["rewards/rejected"] == [pytest.approx(-0.1)]
    assert trainer._metrics["train"]["rewards/margins"] == [pytest.approx(0.3)]
    assert trainer._metrics["train"]["logps/chosen"] == [pytest.approx(-2.0)]
    assert trainer._metrics["train"]["logps/rejected"] == [pytest.approx(-3.0)]


def test_attention_plan_eval_causal_and_host_right_padded_flag() -> None:
    stack = SimpleNamespace(training=False, config=SimpleNamespace(is_causal=True))
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])

    # Right-padded eval NLL (use_cache=False, no KV cache) routes to causal all-ones mask.
    right_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    setattr(right_mask, attention._HOST_RIGHT_PADDED, (True, right_mask._version))
    planned = attention._plan(
        stack, (), {"input_ids": ids, "attention_mask": right_mask, "use_cache": False}, attend=None
    )
    assert planned is not None
    _, routed = planned
    assert routed["attention_mask"].dtype == torch.bool
    assert bool(routed["attention_mask"].all())

    # Left-padded mask (generation prefill) is NEVER rewritten.
    left_mask = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
    assert (
        attention._plan(
            stack, (), {"input_ids": ids, "attention_mask": left_mask, "use_cache": False}, attend=None
        )
        is None
    )

    # Host flag False short-circuits without touching tensor values.
    flagged_false = torch.ones_like(right_mask)
    setattr(flagged_false, attention._HOST_RIGHT_PADDED, (False, flagged_false._version))
    assert (
        attention._plan(
            stack,
            (),
            {"input_ids": ids, "attention_mask": flagged_false, "use_cache": False},
            attend=None,
        )
        is None
    )

    # Generation with use_cache=True or past_key_values is NEVER rewritten.
    assert (
        attention._plan(
            stack, (), {"input_ids": ids, "attention_mask": right_mask, "use_cache": True}, attend=None
        )
        is None
    )
    assert (
        attention._plan(
            stack,
            (),
            {"input_ids": ids, "attention_mask": right_mask, "use_cache": False, "past_key_values": object()},
            attend=None,
        )
        is None
    )


def test_fused_completion_nll_length_sorts_compacts_and_restores_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    seen_batch_widths: list[int] = []
    seen_kept_counts: list[int] = []
    seen_right_padded_flags: list[Any] = []

    class _MockBackbone(torch.nn.Module):
        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = True):
            seen_batch_widths.append(int(input_ids.shape[1]))
            seen_right_padded_flags.append(getattr(attention_mask, attention._HOST_RIGHT_PADDED, None))
            bsz, seq = input_ids.shape
            # Deterministic hidden state encoding token id so every row has a distinct NLL.
            hidden = torch.zeros((bsz, seq, 8), dtype=torch.bfloat16)
            hidden[:, :, 0] = input_ids.to(torch.bfloat16) * 0.1
            return SimpleNamespace(last_hidden_state=hidden)

    torch.manual_seed(0)
    head = torch.nn.Linear(8, 16, bias=False).to(torch.bfloat16)
    backbone = _MockBackbone()

    def fake_liger_ce(
        inp: Any,
        weight: Any,
        target: Any,
        bias: Any = None,
        ignore_index: int = -100,
        reduction: str = "none",
    ) -> Any:
        seen_kept_counts.append(int(inp.shape[0]))
        assert (target != ignore_index).all(), "prompt and pad tokens must be compacted out"
        logits = (inp @ weight.t()).float()
        return torch.nn.functional.cross_entropy(
            logits, target, ignore_index=ignore_index, reduction=reduction
        )

    fake_liger_root = types.ModuleType("liger_kernel")
    fake_liger_tr = types.ModuleType("liger_kernel.transformers")
    fake_liger_fn = types.ModuleType("liger_kernel.transformers.functional")
    fake_liger_fn.liger_fused_linear_cross_entropy = fake_liger_ce  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "liger_kernel", fake_liger_root)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", fake_liger_tr)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.functional", fake_liger_fn)
    monkeypatch.setattr(measure, "_fused_nll_parts", lambda _m: (backbone, head))
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    orig_padded = measure._padded

    def cpu_padded(examples: Any, batch_size: int, pad: int):
        for ids, attn, labels in orig_padded(examples, batch_size, pad):

            class _CpuPassthrough:
                def __init__(self, t: torch.Tensor) -> None:
                    self._t = t

                def to(self, _dev: Any) -> torch.Tensor:
                    return self._t

            yield _CpuPassthrough(ids), _CpuPassthrough(attn), labels

    monkeypatch.setattr(measure, "_padded", cpu_padded)

    # Deliberately unsorted lengths: [3, 9, 4, 8] with batch_size=2.
    # Sorted descending: [9, 8] (width 9) and [4, 3] (width 4)!
    examples = [
        ([1, 2, 3], [-100, -100, 3]),                      # 1 completion token
        ([1, 2, 3, 4, 5, 6, 7, 8, 9], [-100] * 5 + [6, 7, 8, 9]),  # 4 completion tokens
        ([2, 3, 4, 5], [-100, -100, 4, 5]),                # 2 completion tokens
        ([3, 4, 5, 6, 7, 8, 9, 10], [-100] * 5 + [8, 9, 10]),      # 3 completion tokens
    ]
    got = measure._fused_completion_nll(SimpleNamespace(), examples, batch_size=2, device="cuda:0", pad=0)
    assert got is not None
    assert seen_batch_widths == [9, 4]
    assert seen_kept_counts == [7, 3]  # 4+3 in batch 1, 2+1 in batch 2 (prompt/pad excluded!)
    assert [flag for flag, _ver in seen_right_padded_flags] == [True, True]
    assert all(isinstance(ver, int) for _flag, ver in seen_right_padded_flags)
    # Original row order and exact per-row token counts preserved.
    assert [count for _, count in got] == [1, 4, 2, 3]

    # Verify numerical equality against single-row scoring in original order.
    singles = [
        measure._fused_completion_nll(SimpleNamespace(), [ex], batch_size=1, device="cuda:0", pad=0)[0]
        for ex in examples
    ]
    for (nll_got, cnt_got), (nll_want, cnt_want) in zip(got, singles, strict=True):
        assert cnt_got == cnt_want
        assert nll_got == pytest.approx(nll_want, rel=1e-5, abs=1e-5)


def test_heldout_dpo_combines_pairs_and_batches_five_greedy_examples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.eval.test_in_process_measure import _MiniTokenizer, _MockImperativePeftModel

    model = _MockImperativePeftModel()
    tok = _MiniTokenizer()
    rows = [
        {"prompt": f"q{i}:", "chosen": f"good{i}", "rejected": f"bad{i}"}
        for i in range(6)
    ]

    gen_batch_sizes: list[int] = []
    orig_generate = model.generate

    def spy_generate(input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        gen_batch_sizes.append(int(input_ids.shape[0]))
        return orig_generate(input_ids, **kwargs)

    model.generate = spy_generate  # type: ignore[method-assign]

    nll_calls: list[int] = []
    orig_nll = measure.completion_nll

    def spy_nll(m: Any, examples: Any, batch_size: int, device: Any, pad: int):
        nll_calls.append(len(examples))
        return orig_nll(m, examples, batch_size, device, pad)

    monkeypatch.setattr(measure, "completion_nll", spy_nll)

    scored = measure.score_in_process(
        model, tok, rows, batch_size=4, examples=5, max_new_tokens=12, use_adapter=True
    )
    assert scored.metric == "margin"
    assert scored.n == 6
    assert len(scored.answers) == 5
    # Chosen + rejected scored in one combined call (12 rows, not 6 + 6).
    assert nll_calls == [12]
    # All 5 greedy examples ran in one batch of 5 instead of 4 + 1.
    assert gen_batch_sizes == [5]


def test_eval_context_calls_cuda_empty_cache_when_initialized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_calls: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(True))

    dummy = torch.nn.Linear(2, 2)
    dummy.train(True)
    with measure._eval_context(dummy, use_adapter=True):
        assert dummy.training is False
    assert dummy.training is True
    assert empty_calls == [True]


# ---------------------------------------------------------------------------
# Targeted edge-case regression tests (10 review fixes)
# ---------------------------------------------------------------------------


def test_read_metrics_non_cuda_avoids_batched_float64_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 1: CPU and MPS tensors bypass float64 torch.stack batching (MPS rejects float64)."""

    class _DummyTrainer(step._LeanStep):
        def __init__(self) -> None:
            self._actuator_lean_step = step._Walks()
            self._metrics = {"train": defaultdict(list)}
            self._total_train_tokens = 0
            self._tp_size = 1

    def forbid_stack(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("torch.stack must not be called for non-CUDA metric tensors")

    monkeypatch.setattr(torch, "stack", forbid_stack)

    # CPU scalar tensors
    trainer = _DummyTrainer()
    trainer._actuator_lean_step.pending.append(
        [("entropy", torch.tensor(0.5)), ("num_tokens", torch.tensor(12))]
    )
    trainer._actuator_read_metrics()
    assert trainer._metrics["train"]["entropy"] == [pytest.approx(0.5)]
    assert trainer._metrics["train"]["num_tokens"] == [12]
    assert trainer._total_train_tokens == 12

    # Real MPS scalar tensors when MPS is available on Apple Silicon
    if torch.backends.mps.is_available():
        trainer_mps = _DummyTrainer()
        trainer_mps._actuator_lean_step.pending.append(
            [
                ("entropy", torch.tensor(0.25, device="mps", dtype=torch.float32)),
                ("num_tokens", torch.tensor(8, device="mps", dtype=torch.int64)),
            ]
        )
        trainer_mps._actuator_read_metrics()
        assert trainer_mps._metrics["train"]["entropy"] == [pytest.approx(0.25)]
        assert trainer_mps._metrics["train"]["num_tokens"] == [8]
        assert trainer_mps._total_train_tokens == 8


def test_lean_step_train_finally_does_not_mask_error_and_clears_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 2: train() never calls _actuator_read_metrics() in finally:, always thaws/detaches/clears."""
    from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

    class _PoisonTensor:
        def item(self) -> float:
            raise RuntimeError("poisoned cuda metric read")

    class _BaseTrainer:
        def __init__(self, should_raise: bool) -> None:
            self._should_raise = should_raise

        def train(self, *args: Any, **kwargs: Any) -> str:
            if self._should_raise:
                raise ValueError("original training failure")
            return "ok"

    class _Wrapped(step._LeanStep, _BaseTrainer):
        pass

    model = torch.nn.Linear(2, 2)
    walks = step._Walks()
    walks.attach(model)
    walks.freeze()
    walks.pending.append([("entropy", _PoisonTensor())])

    # Seed staging cache to confirm clear_staging() runs in finally:
    fp_ckpt._STAGING[99] = SimpleNamespace(buffers=[torch.zeros(4, dtype=torch.uint8)])  # type: ignore[assignment]

    trainer = _Wrapped(should_raise=True)
    trainer._actuator_lean_step = walks
    trainer._metrics = {"train": defaultdict(list)}
    trainer._total_train_tokens = 0
    trainer._tp_size = 1

    try:
        with pytest.raises(ValueError, match="original training failure"):
            trainer.train()
        assert not walks.pending
        assert walks.frozen is False
        assert walks.attached is None
        assert "train" not in vars(model)
        assert "zero_grad" not in vars(model)
        assert 99 not in fp_ckpt._STAGING
    finally:
        walks.thaw()
        walks.detach()
        fp_ckpt._STAGING.clear()

    # Normal return flushes metrics inside try:, then cleans up in finally:.
    walks_ok = step._Walks()
    walks_ok.attach(model)
    walks_ok.freeze()
    walks_ok.pending.append([("entropy", torch.tensor(1.5)), ("num_tokens", torch.tensor(4))])
    fp_ckpt._STAGING[98] = SimpleNamespace(buffers=[torch.zeros(4, dtype=torch.uint8)])  # type: ignore[assignment]
    trainer_ok = _Wrapped(should_raise=False)
    trainer_ok._actuator_lean_step = walks_ok
    trainer_ok._metrics = {"train": defaultdict(list)}
    trainer_ok._total_train_tokens = 0
    trainer_ok._tp_size = 1
    try:
        assert trainer_ok.train() == "ok"
        assert trainer_ok._metrics["train"]["entropy"] == [pytest.approx(1.5)]
        assert trainer_ok._total_train_tokens == 4
        assert walks_ok.frozen is False
        assert walks_ok.attached is None
        assert 98 not in fp_ckpt._STAGING
    finally:
        walks_ok.thaw()
        walks_ok.detach()
        fp_ckpt._STAGING.clear()


def test_fast_disable_adapters_guards_aux_wrappers_xlora_list_active_and_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 3: AuxiliaryTrainingWrapper/TrainableTokensWrapper, XLoraModel, list active_adapter,
    merged layers, and mid-loop interrupt recovery."""
    import sys
    import types

    class _BaseTuner:
        def disable_adapter_layers(self) -> None:
            pass

    class _BaseTunerLayer(torch.nn.Module):
        def __init__(self, *, merged: bool = False) -> None:
            super().__init__()
            self._disable_adapters = False
            self.merged = merged

    class _AuxiliaryTrainingWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._disable_adapters = False

    class _ModulesToSaveWrapper(_AuxiliaryTrainingWrapper):
        pass

    class _TrainableTokensWrapper(_AuxiliaryTrainingWrapper):
        pass

    class _LoraModel(_BaseTuner):
        pass

    class _XLoraModel(_BaseTuner):
        def disable_adapter_layers(self) -> None:
            pass

    fake_peft = types.ModuleType("peft")
    fake_tuners = types.ModuleType("peft.tuners")
    fake_tuners_utils = types.ModuleType("peft.tuners.tuners_utils")
    fake_tuners_utils.BaseTuner = _BaseTuner  # type: ignore[attr-defined]
    fake_tuners_utils.BaseTunerLayer = _BaseTunerLayer  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("peft.utils")
    fake_other = types.ModuleType("peft.utils.other")
    fake_other.AuxiliaryTrainingWrapper = _AuxiliaryTrainingWrapper  # type: ignore[attr-defined]
    fake_other.ModulesToSaveWrapper = _ModulesToSaveWrapper  # type: ignore[attr-defined]
    fake_other.TrainableTokensWrapper = _TrainableTokensWrapper  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("peft", fake_peft),
        ("peft.tuners", fake_tuners),
        ("peft.tuners.tuners_utils", fake_tuners_utils),
        ("peft.utils", fake_utils),
        ("peft.utils.other", fake_other),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    def _cfg(
        *, bias: str = "none", is_prompt_learning: bool = False, is_adaption_prompt: bool = False
    ) -> Any:
        return SimpleNamespace(
            bias=bias,
            is_prompt_learning=is_prompt_learning,
            is_adaption_prompt=is_adaption_prompt,
        )

    class _FakePeftModel(torch.nn.Module):
        def __init__(self, tuner: Any, layers: list[torch.nn.Module], active_adapters: Any) -> None:
            super().__init__()
            self.base_model = tuner
            self.layers = torch.nn.ModuleList(layers)
            self.peft_config = {"default": _cfg(), "aux": _cfg()}
            self.active_adapter = []  # Unhashable list must NEVER crash can_fast_disable_adapters!
            self.active_adapters = active_adapters
            self._adapters_disabled = False

    # 1. Includes TrainableTokensWrapper alongside BaseTunerLayer
    lora_layer = _BaseTunerLayer()
    tok_wrapper = _TrainableTokensWrapper()
    model = _FakePeftModel(_LoraModel(), [lora_layer, tok_wrapper], ["default"])
    walks = step._Walks()
    assert walks.can_fast_disable_adapters(model) is True
    found = walks.adapters_of(model)
    assert lora_layer in found and tok_wrapper in found
    with walks.fast_disable_adapters(model):
        assert lora_layer._disable_adapters is True
        assert tok_wrapper._disable_adapters is True
        assert model._adapters_disabled is True
    assert lora_layer._disable_adapters is False
    assert tok_wrapper._disable_adapters is False
    assert model._adapters_disabled is False

    # 2. XLoraModel overriding disable_adapter_layers is rejected
    xlora = _FakePeftModel(_XLoraModel(), [_BaseTunerLayer()], ["default"])
    assert step._Walks().can_fast_disable_adapters(xlora) is False

    # 3. Empty / string / non-str / bad second adapter in active_adapters are rejected without crashing
    for bad_active in ([], "default", [123], [[]], ["default", "missing"]):
        m_bad = _FakePeftModel(_LoraModel(), [_BaseTunerLayer()], bad_active)
        assert step._Walks().can_fast_disable_adapters(m_bad) is False

    m_bias = _FakePeftModel(_LoraModel(), [_BaseTunerLayer()], ["default", "aux"])
    m_bias.peft_config["aux"] = _cfg(bias="lora_only")
    assert step._Walks().can_fast_disable_adapters(m_bias) is False

    m_prompt = _FakePeftModel(_LoraModel(), [_BaseTunerLayer()], ["default", "aux"])
    m_prompt.peft_config["aux"] = _cfg(is_prompt_learning=True)
    assert step._Walks().can_fast_disable_adapters(m_prompt) is False

    # 4. Merged layer is rejected
    m_merged = _FakePeftModel(_LoraModel(), [_BaseTunerLayer(merged=True)], ["default"])
    assert step._Walks().can_fast_disable_adapters(m_merged) is False

    # 5. Mid-loop exception during disable still restores already-toggled layers in finally:
    class _FailingLayer(_BaseTunerLayer):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_disable_adapters" and value is True:
                raise RuntimeError("interrupt mid-loop")
            super().__setattr__(name, value)

    first = _BaseTunerLayer()
    failing = _FailingLayer()
    m_fail = _FakePeftModel(_LoraModel(), [first, failing], ["default"])
    walks_fail = step._Walks()
    with pytest.raises(RuntimeError, match="interrupt mid-loop"):
        with walks_fail.fast_disable_adapters(m_fail):
            pass
    assert first._disable_adapters is False
    assert failing._disable_adapters is False
    assert m_fail._adapters_disabled is False

    # 6. Older PEFT lacking AuxiliaryTrainingWrapper falls back cleanly to ModulesToSaveWrapper
    delattr(fake_other, "AuxiliaryTrainingWrapper")
    mod_save = _ModulesToSaveWrapper()
    m_old = _FakePeftModel(_LoraModel(), [_BaseTunerLayer(), mod_save], ["default"])
    found_old = step._Walks().adapters_of(m_old)
    assert mod_save in found_old


def test_fused_completion_nll_triton_probe_fallback_and_oom_reraise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 4: probe once per (device, dtype, vocab), fall back on Triton errors, re-raise OOM."""
    import importlib.util
    import sys
    import types

    from actuator.adapters.trl.fastpath import loss as fp_loss

    class _FakeBackbone(torch.nn.Module):
        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = True):
            bsz, seq = input_ids.shape
            hidden = torch.ones((bsz, seq, 8), dtype=torch.bfloat16)
            return SimpleNamespace(last_hidden_state=hidden)

    # Simulate a CUDA-typed device attribute on weight so use_triton activates on CPU tests.
    class _FakeWeight(torch.Tensor):
        pass

    base_w = torch.randn((16, 8), dtype=torch.bfloat16)

    class _FakeDevice:
        type = "cuda"
        index = 0

        def __hash__(self) -> int:
            return hash(("fake_cuda", 0))

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeDevice)

    fake_dev = _FakeDevice()

    class _WeightProxy:
        dtype = base_w.dtype

        @property
        def device(self) -> Any:
            return fake_dev

        def size(self, dim: int) -> int:
            return base_w.size(dim)

        def t(self) -> torch.Tensor:
            return base_w.t()

    fake_head = SimpleNamespace(weight=_WeightProxy(), bias=None)
    backbone = _FakeBackbone()

    class _CpuHidden(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> Any:
            return torch.Tensor._make_subclass(cls, data, False)

        def to(self, *args: Any, **kwargs: Any) -> Any:
            dtype = kwargs.get("dtype")
            out = super().to(dtype=dtype) if dtype is not None else self
            return out

    class _BackboneWrap(torch.nn.Module):
        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = True):
            out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
            return SimpleNamespace(last_hidden_state=_CpuHidden(out.last_hidden_state))

    orig_padded = measure._padded

    def cpu_padded(examples: Any, batch_size: int, pad: int):
        for ids, attn, labels in orig_padded(examples, batch_size, pad):

            class _Pass:
                def __init__(self, t: torch.Tensor) -> None:
                    self._t = t

                def to(self, _dev: Any) -> torch.Tensor:
                    return self._t

                def __getitem__(self, item: Any) -> Any:
                    return _Pass(self._t[item])

            yield _Pass(ids), _Pass(attn), _Pass(labels)

    monkeypatch.setattr(measure, "_padded", cpu_padded)
    monkeypatch.setattr(measure, "_fused_nll_parts", lambda _m: (_BackboneWrap(), fake_head))
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "triton" else None)

    liger_calls: list[int] = []

    def fake_liger_ce(
        inp: Any,
        weight: Any,
        target: Any,
        bias: Any = None,
        ignore_index: int = -100,
        reduction: str = "none",
    ) -> Any:
        liger_calls.append(int(inp.shape[0]))
        logits = (inp @ weight.t()).float()
        return torch.nn.functional.cross_entropy(
            logits, target, ignore_index=ignore_index, reduction=reduction
        )

    fake_liger_root = types.ModuleType("liger_kernel")
    fake_liger_tr = types.ModuleType("liger_kernel.transformers")
    fake_liger_fn = types.ModuleType("liger_kernel.transformers.functional")
    fake_liger_fn.liger_fused_linear_cross_entropy = fake_liger_ce  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "liger_kernel", fake_liger_root)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", fake_liger_tr)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.functional", fake_liger_fn)

    examples = [([1, 2, 3], [-100, 2, 3])]

    # Case A: _trial fails -> probed once, cached, falls back to Liger.
    monkeypatch.setattr(measure, "_TRITON_NLL_PROBED", {})
    trial_calls: list[Any] = []

    def fail_trial(dtype: Any, vocab: int, dev: Any, **_kw: Any) -> str:
        trial_calls.append((dtype, vocab, dev))
        return "TritonError: broken install"

    monkeypatch.setattr(fp_loss, "_trial", fail_trial)
    res1 = measure._fused_completion_nll(SimpleNamespace(), examples, 2, "cuda:0", pad=0)
    res2 = measure._fused_completion_nll(SimpleNamespace(), examples, 2, "cuda:0", pad=0)
    assert res1 is not None and res2 is not None
    assert len(trial_calls) == 1  # cached!
    assert liger_calls == [2, 2]

    # Case B: _trial succeeds, runtime fused_token_nll raises non-OOM -> falls back to Liger, or None without Liger.
    monkeypatch.setattr(measure, "_TRITON_NLL_PROBED", {})
    monkeypatch.setattr(fp_loss, "_trial", lambda *_a, **_kw: None)

    def boom_triton(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("triton runtime crash")

    monkeypatch.setattr(fp_loss, "fused_token_nll", boom_triton)
    liger_calls.clear()
    res_fb = measure._fused_completion_nll(SimpleNamespace(), examples, 2, "cuda:0", pad=0)
    assert res_fb is not None
    assert liger_calls == [2]

    # Without Liger importable, returns None cleanly so caller falls back to unfused completion_nll.
    monkeypatch.setattr(measure, "_TRITON_NLL_PROBED", {})
    monkeypatch.setattr(measure, "_import_liger_ce", lambda: None)
    assert measure._fused_completion_nll(SimpleNamespace(), examples, 2, "cuda:0", pad=0) is None

    # Case C: torch.cuda.OutOfMemoryError is NEVER swallowed!
    monkeypatch.setattr(measure, "_TRITON_NLL_PROBED", {})

    def oom_triton(*_a: Any, **_kw: Any) -> Any:
        raise torch.cuda.OutOfMemoryError("cuda oom")

    monkeypatch.setattr(fp_loss, "fused_token_nll", oom_triton)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="cuda oom"):
        measure._fused_completion_nll(SimpleNamespace(), examples, 2, "cuda:0", pad=0)


def test_fused_cross_entropy_per_token_need_true_no_entropy_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 5: per_token=True and compute_entropy=False returns (losses, None) even when need=True."""
    from actuator.adapters.trl.fastpath import loss as fp_loss

    class _MockKernel:
        def __getitem__(self, _grid: Any) -> Any:
            def _launch(
                logits: torch.Tensor,
                targets: torch.Tensor,
                inverse: torch.Tensor,
                per_row: torch.Tensor,
                start: int,
                positions: int,
                stride: int,
                vocab: int,
                cap_val: float,
                **kwargs: Any,
            ) -> None:
                assert kwargs["COMPUTE_GRAD"] is True
                assert kwargs["COMPUTE_ENTROPY"] is False
                assert per_row.shape == (3, positions)
                end = start + logits.size(0)
                per_row[0, start:end] = 1.25
                per_row[1, start:end] = 0.0
                logits.fill_(0.5)

            return _launch

    monkeypatch.setattr(fp_loss, "_KERNEL", _MockKernel())
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    hidden = torch.randn(4, 8, requires_grad=True)
    weight = torch.randn(16, 8)
    targets = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    divisor = torch.ones(())

    losses, entropies = fp_loss._FusedCrossEntropy.apply(
        hidden, weight, targets, divisor, 4, True, True, 0.0, False
    )
    assert entropies is None
    assert losses.shape == (4,)
    assert torch.allclose(losses, torch.full((4,), 1.25))
    losses.sum().backward()
    assert hidden.grad is not None and hidden.grad.shape == hidden.shape


def test_lean_dpo_return_outputs_true_delegates_to_super() -> None:
    """Fix 6: _LeanDPO._compute_loss(..., return_outputs=True) flushes metrics & delegates to super()."""
    super_calls: list[bool] = []
    sentinel_outputs = SimpleNamespace(logits=torch.zeros((2, 4, 8)))

    class _BaseDPO:
        def _compute_loss(
            self, model: Any, inputs: Any, return_outputs: bool = False
        ) -> Any:
            super_calls.append(return_outputs)
            loss = torch.tensor(0.42)
            return (loss, sentinel_outputs) if return_outputs else loss

    class _Sub(step._LeanDPO, _BaseDPO):
        pass

    trainer = _Sub()
    trainer.model = torch.nn.Linear(2, 2)
    trainer.model.train(True)
    trainer.use_liger_kernel = True
    trainer.use_weighting = False
    trainer.f_divergence_type = "reverse_kl"
    trainer.precompute_ref_logps = False
    trainer.loss_types = ["sigmoid"]
    trainer._metrics = {"train": defaultdict(list)}
    trainer._total_train_tokens = 0
    trainer._tp_size = 1
    trainer._actuator_lean_step = step._Walks()
    trainer._actuator_lean_step.pending.append([("entropy", torch.tensor(0.5))])

    loss_val, outputs = trainer._compute_loss(trainer.model, {}, return_outputs=True)
    assert super_calls == [True]
    assert float(loss_val) == pytest.approx(0.42)
    assert outputs is sentinel_outputs
    assert not trainer._actuator_lean_step.pending
    assert trainer._metrics["train"]["entropy"] == [pytest.approx(0.5)]


def test_checkpoint_bypasses_no_grad_verifies_kwargs_layers_and_func() -> None:
    """Fix 7: _checkpoint_bypasses_no_grad checks _TORCH_ONLY kwargs, registered layers, and func."""
    from functools import partial

    from transformers import Qwen2Config, Qwen2ForCausalLM, modeling_utils

    from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

    orig_ckpt = modeling_utils.checkpoint
    orig_replaced = list(fp_ckpt._REPLACED)
    orig_layers = set(fp_ckpt._LAYERS)
    orig_last = set(fp_ckpt._LAST)
    try:
        fp_ckpt.install()
        cfg = Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        fp_ckpt.register(list(model.model.layers))

        def _trainer(gc_kwargs: dict[str, Any] | None = None) -> Any:
            return SimpleNamespace(
                model=model,
                args=SimpleNamespace(
                    gradient_checkpointing_kwargs=gc_kwargs
                    if gc_kwargs is not None
                    else {"use_reentrant": False}
                ),
                actuator_fast_path={"compile_layers": {"active": True}},
                _actuator_lean_step=step._Walks(),
            )

        # 1. Properly registered layers + fp_ckpt.checkpoint func -> True (and cached on _Walks)
        tr = _trainer()
        assert step._checkpoint_bypasses_no_grad(tr) is True
        assert tr._actuator_lean_step.ckpt_bypass is not None
        assert tr._actuator_lean_step.ckpt_bypass[2] is True

        # 2. _TORCH_ONLY kwarg -> False
        for key in ("context_fn", "determinism_check", "debug"):
            assert step._checkpoint_bypasses_no_grad(_trainer({key: "x"})) is False

        # 3. Unregistered checkpointed layer -> False
        fp_ckpt._LAYERS.discard(model.model.layers[1])
        assert step._checkpoint_bypasses_no_grad(_trainer()) is False
        fp_ckpt._LAYERS.add(model.model.layers[1])
        assert step._checkpoint_bypasses_no_grad(_trainer()) is True

        # 4. Extra unregistered module with gradient_checkpointing=True -> False
        extra = torch.nn.Linear(4, 4)
        extra.gradient_checkpointing = True  # type: ignore[attr-defined]
        extra._gradient_checkpointing_func = partial(fp_ckpt.checkpoint, use_reentrant=False)  # type: ignore[attr-defined]
        model.add_module("extra_ckpt", extra)
        assert step._checkpoint_bypasses_no_grad(_trainer()) is False
        delattr(model, "extra_ckpt")
        assert step._checkpoint_bypasses_no_grad(_trainer()) is True

        # 5. Layer bound to stock torch checkpoint instead of fp_ckpt.checkpoint -> False
        saved_fn = model.model.layers[0]._gradient_checkpointing_func
        model.model.layers[0]._gradient_checkpointing_func = partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=False
        )
        try:
            assert step._checkpoint_bypasses_no_grad(_trainer()) is False
        finally:
            model.model.layers[0]._gradient_checkpointing_func = saved_fn
    finally:
        modeling_utils.checkpoint = orig_ckpt
        fp_ckpt._REPLACED[:] = orig_replaced
        fp_ckpt._LAYERS.clear()
        fp_ckpt._LAYERS.update(orig_layers)
        fp_ckpt._LAST.clear()
        fp_ckpt._LAST.update(orig_last)


def test_heldout_gen_batch_oom_retries_at_base_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 8: OOM when gen_batch > batch clears CUDA cache and retries at batch_size=batch."""
    from tests.eval.test_in_process_measure import _MiniTokenizer, _MockImperativePeftModel

    model = _MockImperativePeftModel()
    tok = _MiniTokenizer()
    rows = [{"prompt": f"q{i}:", "completion": f"ans{i}"} for i in range(6)]

    seen_batches: list[int] = []
    empty_calls: list[bool] = []
    orig_greedy = measure._greedy_detailed

    def oom_on_five(*args: Any, **kwargs: Any) -> Any:
        bs = kwargs["batch_size"]
        seen_batches.append(bs)
        if bs > 4:
            raise torch.cuda.OutOfMemoryError("oom on batched 5")
        return orig_greedy(*args, **kwargs)

    monkeypatch.setattr(measure, "_greedy_detailed", oom_on_five)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(True))

    scored = measure.score_in_process(
        model, tok, rows, batch_size=4, examples=5, max_new_tokens=12, use_adapter=True
    )
    assert seen_batches == [5, 4]
    assert len(empty_calls) >= 1
    assert len(scored.answers) == 5

    # When gen_batch == batch (no upscaling), OutOfMemoryError propagates immediately.
    def always_oom(*_args: Any, **_kwargs: Any) -> Any:
        raise torch.cuda.OutOfMemoryError("base batch oom")

    monkeypatch.setattr(measure, "_greedy_detailed", always_oom)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="base batch oom"):
        measure.score_in_process(
            model, tok, rows, batch_size=4, examples=4, max_new_tokens=12, use_adapter=True
        )


def test_device_staging_nested_guard_drop_before_alloc_and_clear_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 9: _DeviceStaging nested in_use guard, drop-before-alloc, and clear_staging()."""
    from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

    class _FakeEvent:
        def record(self, _stream: Any = None) -> None:
            pass

    class _FakeStream:
        def wait_event(self, _ev: Any) -> None:
            pass

        def wait_stream(self, _st: Any) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(fp_ckpt, "_STAGING", {})
    monkeypatch.setattr(fp_ckpt, "_STREAMS", {})

    staging = fp_ckpt._DeviceStaging(0)
    assert staging.in_use == [False, False]

    # 1. ensure_slot calls record_stream and clears self.buffers[slot] BEFORE allocating replacement
    recorded_streams: list[Any] = []

    class _TrackedBuf:
        def __init__(self, size: int) -> None:
            self._size = size

        def numel(self) -> int:
            return self._size

        def record_stream(self, st: Any) -> None:
            recorded_streams.append(st)

    main_stream, copy_stream = _FakeStream(), _FakeStream()
    staging.buffers[0] = _TrackedBuf(16)  # type: ignore[list-item]

    orig_empty = torch.empty
    slot_during_alloc: list[Any] = []

    def spy_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        slot_during_alloc.append(staging.buffers[0])
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spy_empty)
    new_buf = staging.ensure_slot(0, 64, torch.device("cpu"), main_stream, copy_stream)
    assert recorded_streams == [main_stream, copy_stream]
    assert slot_during_alloc == [None]  # old buffer dropped before replacement allocated!
    assert new_buf.numel() == 64 + 16
    assert staging.buffers[0] is new_buf

    # 2. Nested checkpoint guard falls back to read_back() when in_use[slot] is True
    fp_ckpt._STAGING[0] = staging
    staging.in_use[1] = True
    fallback_called: list[bool] = []
    host = object.__new__(fp_ckpt._Host)
    host.device = torch.device("cpu")
    host.slot = 1
    host.nbytes = 16
    host.dtype = torch.float32
    host.shape = torch.Size([4])
    host.buffer = None
    monkeypatch.setattr(fp_ckpt, "_staging", lambda _dev: staging)

    def fake_read_back() -> torch.Tensor:
        fallback_called.append(True)
        return torch.zeros(4)

    host.read_back = fake_read_back  # type: ignore[method-assign]
    tensor, release = host.read_back_staged()
    assert fallback_called == [True]
    assert release is None
    assert staging.in_use[1] is True  # outer owner's in_use flag untouched
    assert tensor.shape == (4,)

    # 3. Exception inside read_back_staged resets in_use[slot] back to False
    staging.in_use[0] = False
    host.slot = 0
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: main_stream)
    monkeypatch.setattr(fp_ckpt, "_stream", lambda _d: copy_stream)

    def boom_ensure(*_a: Any, **_kw: Any) -> Any:
        assert staging.in_use[0] is True
        raise RuntimeError("alloc boom")

    monkeypatch.setattr(staging, "ensure_slot", boom_ensure)
    with pytest.raises(RuntimeError, match="alloc boom"):
        host.read_back_staged()
    assert staging.in_use[0] is False

    # 4. clear_staging() releases cached staging buffers and clears _STAGING
    assert 0 in fp_ckpt._STAGING
    fp_ckpt.clear_staging()
    assert fp_ckpt._STAGING == {}
    assert staging.buffers == [None, None]


def test_attention_plan_mutation_float_mask_and_eval_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 10: _HOST_RIGHT_PADDED version check catches in-place mutation, float masks rejected
    in both send_to_device and _plan, and eval mode with position_ids is not rewritten."""
    import accelerate.data_loader as accel_loader

    eval_stack = SimpleNamespace(training=False, config=SimpleNamespace(is_causal=True))
    train_stack = SimpleNamespace(training=True, config=SimpleNamespace(is_causal=True))
    ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])

    # 1. In-place mutation invalidates stamped (True, version) and catches newly left-padded mask
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    setattr(mask, attention._HOST_RIGHT_PADDED, (True, mask._version))
    assert (
        attention._plan(
            eval_stack, (), {"input_ids": ids, "attention_mask": mask, "use_cache": False}, attend=None
        )
        is not None
    )
    mask[0, 0] = 0  # in-place mutation makes row 0 left-padded and bumps mask._version!
    assert (
        attention._plan(
            eval_stack, (), {"input_ids": ids, "attention_mask": mask, "use_cache": False}, attend=None
        )
        is None
    )

    # 2. Floating-point additive masks are rejected in _plan (both train & eval)
    float_mask = torch.zeros((2, 4), dtype=torch.float32)
    assert (
        attention._plan(
            train_stack, (), {"input_ids": ids, "attention_mask": float_mask, "use_cache": False}, attend=None
        )
        is None
    )
    assert (
        attention._plan(
            eval_stack, (), {"input_ids": ids, "attention_mask": float_mask, "use_cache": False}, attend=None
        )
        is None
    )

    # 3. Eval mode with explicit position_ids is NOT rewritten
    fresh_right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    setattr(fresh_right, attention._HOST_RIGHT_PADDED, (True, fresh_right._version))
    pos = torch.arange(4).unsqueeze(0).expand(2, 4)
    assert (
        attention._plan(
            eval_stack,
            (),
            {"input_ids": ids, "attention_mask": fresh_right, "position_ids": pos, "use_cache": False},
            attend=None,
        )
        is None
    )

    # 4. send_to_device stamps (right_padded, version) on int masks and skips float masks
    class _MovedMask(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> Any:
            return torch.Tensor._make_subclass(cls, data, False)

        @property
        def device(self) -> Any:  # type: ignore[override]
            return SimpleNamespace(type="cuda")

    def fake_send(batch: Any, *_a: Any, **_kw: Any) -> Any:
        return {
            k: (_MovedMask(v.clone()) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

    monkeypatch.setattr(accel_loader, "send_to_device", fake_send)
    attention._carry_host_positions()
    moved_int = accel_loader.send_to_device({"attention_mask": torch.tensor([[1, 1, 0], [1, 0, 0]])})
    stamped = getattr(moved_int["attention_mask"], attention._HOST_RIGHT_PADDED, None)
    assert stamped == (True, moved_int["attention_mask"]._version)

    moved_float = accel_loader.send_to_device({"attention_mask": torch.zeros((2, 3), dtype=torch.float32)})
    assert getattr(moved_float["attention_mask"], attention._HOST_RIGHT_PADDED, None) is None
