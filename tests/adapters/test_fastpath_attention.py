"""Actuator's attention function against transformers' own SDPA attention as the oracle: the same
weights loaded with ``attn_implementation="sdpa"`` compute each batch with the masks transformers
builds.

The consumer is every training run on the actuator engine. A route that changed the output at a
labelled position, or let one packed example see another, would train a different model with no
error anywhere, and review cannot see arithmetic. Each test also reads which route ran from
``attention.counts()``, because matching the oracle by falling back to transformers' own path would
prove nothing about the fast route.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from actuator.adapters.trl.fastpath import attention  # noqa: E402

LAYERS = 2

ARGUMENTS = SimpleNamespace(mixed_precision="no")
"""The trainer's arguments as ``attention.install`` reads them: these tests run the model outside a
trainer, with no autocast, so the attention computes in the model's own dtype."""


def _models(dtype, device):
    """A tiny random Qwen2 model (grouped key and value heads, biased query, key and value
    projections, as Qwen2.5 has) twice with the same weights: one on transformers' SDPA attention,
    one on Actuator's function with its hook installed, both in training mode. An initializer
    range of 0.2 makes the attention scores spread (a few units), so a wrong mask, scale or head
    grouping moves the logits far beyond rounding."""
    config = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        initializer_range=0.2,
    )
    torch.manual_seed(0)
    reference = transformers.Qwen2ForCausalLM(config).to(device=device, dtype=dtype)
    fast = copy.deepcopy(reference)
    if not hasattr(fast, "set_attn_implementation"):
        pytest.skip("installed transformers does not support set_attn_implementation")
    fast.set_attn_implementation(attention.register())
    report = attention.install(fast, ARGUMENTS)
    assert report["active"], report["why_not"]
    assert report["modules"] == LAYERS
    reference.train()
    fast.train()
    return reference, fast


@pytest.mark.parametrize("declared", ["qwen2", "qwen3_5", "gemma4", "gpt_oss"])
def test_padding_free_is_offered_only_where_every_layer_that_mixes_positions_takes_the_route(
    declared, tmp_path
):
    """Padding-free batching on this engine is offered exactly where the attention function is
    loaded (``attention_model_problem``, the answer ``appliance.padding_free_unavailable`` gives
    ``actuator train``). A family offered it whose layers did not all see a packed row's
    boundaries would train on rows whose examples leak into each other, with nothing raised. Each
    case is a checkpoint's configuration as its ``config.json`` declares it (the image-text
    ``qwen3_5`` and ``gemma4``, whose text decoders are the families ``qwen3_5_text`` and
    ``gemma4_text``): Qwen2 is offered it; Qwen3.5 (Gated DeltaNet layers), Gemma 4 (sliding
    windows) and gpt-oss (sinks, sliding windows) are not, each with its family's clause."""
    from transformers import AutoConfig

    from actuator.adapters.trl.fastpath import attention_model_problem
    from actuator.adapters.trl.fastpath.families import ASIDE, family

    try:
        config = AutoConfig.for_model(declared)
    except ValueError:
        pytest.skip(f"installed transformers does not recognize model_type {declared!r}")
    config.save_pretrained(tmp_path)
    clause = ASIDE.get(family(config), {}).get("stack")
    problem = attention_model_problem(str(tmp_path))
    assert (problem is None) == (clause is None), problem
    assert clause is None or clause in problem, problem


def _routes_taken(before):
    after = attention.counts()
    return {route: after[route] - before[route] for route in after}


def test_right_padded_rows_drop_the_mask_and_match_sdpa_at_every_labelled_position():
    """Right padding takes the causal route (no mask) and equals transformers' masked computation
    at every position TRL's collator labels, which are the positions its attention mask marks
    real. Left padding keeps transformers' mask, since dropping it there would let real tokens
    attend to padding. Float64 on the CPU, where the two computations differ only in the order of
    floating-point operations; the model's RMSNorm normalizes in float32 (transformers 5.15.1
    ``modeling_qwen2.py:247-252``), so that difference can surface as float32 rounding, parts in
    1e7. 1e-5 sits above that, and far below the change a padded key reaching a real token would
    make with attention scores of a few units."""
    reference, fast = _models(torch.float64, "cpu")
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (2, 12))
    right = torch.ones(2, 12, dtype=torch.long)
    right[1, 8:] = 0
    left = torch.ones(2, 12, dtype=torch.long)
    left[1, :4] = 0
    for mask, route in ((right, "causal"), (left, "masked")):
        before = attention.counts()
        with torch.no_grad():
            expected = reference(input_ids=ids, attention_mask=mask, use_cache=False).logits
            got = fast(input_ids=ids, attention_mask=mask, use_cache=False).logits
        assert _routes_taken(before) == {"varlen": 0, "causal": 0, "masked": 0, route: LAYERS}
        labelled = mask.bool()
        torch.testing.assert_close(got[labelled], expected[labelled], rtol=1e-5, atol=1e-5)


def test_packed_rows_run_the_variable_length_kernel_and_keep_examples_apart():
    """A padding-free row of three examples (position ids restarting at 0, no mask, as TRL's
    collator builds it) runs torch's variable-length kernel in every layer, equals transformers'
    SDPA attention under its block-diagonal mask at every labelled position (all but each
    example's first token), and changing the middle example's tokens leaves the other two
    examples' logits bit for bit unchanged: every operation on their tokens reads only their own
    tokens, with shapes unchanged. bfloat16, because the kernel takes only half precision: the
    kernel and SDPA's masked kernel round differently, and 5e-2 (absolute and relative, at logits
    of order one) allows a few bfloat16 roundings through two layers."""
    why_not = attention.unavailable()
    if why_not is not None:
        pytest.skip(f"torch's variable-length attention cannot run here: {why_not}")
    reference, fast = _models(torch.bfloat16, "cuda")
    lengths = (5, 9, 3)
    middle = slice(5, 14)
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (1, sum(lengths)), device="cuda")
    positions = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).to("cuda")
    labelled = positions[0] != 0
    before = attention.counts()
    with torch.no_grad():
        expected = reference(input_ids=ids, position_ids=positions, use_cache=False).logits
        got = fast(input_ids=ids, position_ids=positions, use_cache=False).logits
    assert _routes_taken(before) == {"varlen": LAYERS, "causal": 0, "masked": 0}
    torch.testing.assert_close(got[0, labelled], expected[0, labelled], rtol=5e-2, atol=5e-2)

    changed = ids.clone()
    changed[0, middle] = (changed[0, middle] + 1) % 64
    with torch.no_grad():
        moved = fast(input_ids=changed, position_ids=positions, use_cache=False).logits
    others = torch.ones(sum(lengths), dtype=torch.bool, device="cuda")
    others[middle] = False
    assert not torch.equal(moved[0, middle], got[0, middle])
    assert torch.equal(moved[0, others], got[0, others])


def test_packed_row_gradients_of_query_key_and_value_match_sdpa_under_the_block_diagonal_mask():
    """The backward of a packed row's attention: the gradients of the query, the key and the value
    through the registered function, on the kernel, equal those through transformers' SDPA
    function under the block-diagonal mask transformers builds for the same row. The forward case
    cannot see this: the kernel's backward is torch's derivative of the operator the function
    calls, its source is not in torch's wheel, and a wrong gradient would train silently.

    The row is the forward case's: three examples of unequal lengths, 4 query heads sharing 2 key
    and value heads, bfloat16 on the GPU, the inputs laid out as transformers' attention passes
    them (a transposed view of ``(batch, tokens, heads, head size)``). The route is asserted twice:
    the install gives no reason the kernel cannot be taken (``varlen_why_not`` is ``None``), and
    the row counts as ``varlen`` in every layer, whose pre-hook counts it (``_count_call``), so the
    lengths the function is then called with exist; given them, the function has no route but the
    kernel, and the case cannot pass on the block-diagonal mask.

    The scalar is the sum of the output weighted elementwise by a fixed random tensor (unit
    normal), so the gradient arriving at the output differs at every token, head and channel. A
    plain sum would send the same gradient to every token and channel, and the softmax's weights,
    which sum to one in each row, would cancel much of it in the query and key gradients. Under the
    weighting, a gradient that is zero, the same at every token, taken through the wrong mask or
    missing one head of a group differs from the reference by the order of the gradient itself.
    (Each example's first query attends only to itself, so its gradient is zero, up to rounding,
    on both sides.)

    The tolerance is the forward case's, 5e-2 absolute and relative, and it is not wider. bfloat16
    keeps 8 significant bits, so one step is at most 2^-7 of a value: 2^-6 between 2 and 4, 2^-5
    between 4 and 8. The two sides are different kernels, each rounding its intermediate results
    to bfloat16 at points of its own, and transformers' side also returns each query head's key and
    value gradients in bfloat16 and sums them over the group afterwards (``repeat_kv``'s backward,
    ``integrations/sdpa_attention.py:15-24``, since a mask keeps grouped heads out of SDPA,
    ``:27-36``). So they may differ by a few steps; 5e-2 plus 5% of the value admits that, and
    nothing of the order of the gradient."""
    why_not = attention.unavailable()
    if why_not is not None:
        pytest.skip(f"torch's variable-length attention cannot run here: {why_not}")
    from transformers.masking_utils import create_causal_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    reference, fast = _models(torch.bfloat16, "cuda")
    report = attention.install(fast, ARGUMENTS)
    assert report["varlen_why_not"] is None, report["varlen_why_not"]
    lengths = (5, 9, 3)
    tokens = sum(lengths)
    positions = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).to("cuda")
    seen = {}
    capture = fast.model.layers[0].register_forward_pre_hook(
        lambda layer, args, kwargs: seen.update(kwargs), with_kwargs=True
    )
    before = attention.counts()
    with torch.no_grad():
        ids = torch.zeros(1, tokens, dtype=torch.long, device="cuda")
        fast(input_ids=ids, position_ids=positions, use_cache=False)
    capture.remove()
    assert _routes_taken(before) == {"varlen": LAYERS, "causal": 0, "masked": 0}
    packed = seen[attention.PACKED_ROWS_KWARG]

    torch.manual_seed(2)
    leaves = [
        torch.randn(1, tokens, heads, 16, device="cuda", dtype=torch.bfloat16)
        for heads in (4, 2, 2)
    ]
    upstream = torch.randn(1, tokens, 4, 16, device="cuda", dtype=torch.bfloat16)

    def gradients(function, module, mask, **extra):
        inputs = [leaf.clone().requires_grad_() for leaf in leaves]
        query, key, value = (tensor.transpose(1, 2) for tensor in inputs)
        output, _ = function(
            module,
            query,
            key,
            value,
            mask,
            dropout=0.0,
            scaling=module.scaling,
            sliding_window=None,
            position_ids=positions,
            **extra,
        )
        return torch.autograd.grad(output, inputs, upstream)

    got = gradients(
        ALL_ATTENTION_FUNCTIONS[attention.NAME],
        fast.model.layers[0].self_attn,
        None,
        **{attention.PACKED_ROWS_KWARG: packed},
    )
    mask = create_causal_mask(
        config=reference.config,
        inputs_embeds=torch.empty(
            1, tokens, reference.config.hidden_size, device="cuda", dtype=torch.bfloat16
        ),
        attention_mask=None,
        past_key_values=None,
        position_ids=positions,
    )
    expected = gradients(ALL_ATTENTION_FUNCTIONS["sdpa"], reference.model.layers[0].self_attn, mask)
    for name, gradient, oracle in zip(("query", "key", "value"), got, expected, strict=True):
        torch.testing.assert_close(
            gradient, oracle, rtol=5e-2, atol=5e-2, msg=lambda text, name=name: f"{name}: {text}"
        )
