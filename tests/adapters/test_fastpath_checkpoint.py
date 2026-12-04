"""The engine's checkpoint around the compiled regions against torch's checkpoint, on a GPU.

Consumer: every SFT run on Actuator's own engine whose layers compile (``compile_layers``), the
default recipe's LoRA dropout of 0.05 among them. The checkpoint runs a layer's forward and, in the
backward, a replay that leaves out the MLP's down product, as two compiled graphs: a replay that
drew other dropout masks than its forward, or skipped work its backward needs, would train on
gradients of a loss nobody computed, and nothing would say so (measured once, before the regions
drew masks as eager does: gradients 19 % apart at the median). Skips without CUDA, Triton or
``torch.compile``.
"""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft", reason="the TRL adapter needs the trl extra")
pytest.importorskip("triton", reason="Triton is not installed")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from actuator.adapters.trl.fastpath import checkpoint, lora  # noqa: E402
from actuator.adapters.trl.fastpath import compile as compiling  # noqa: E402


def _model(base, regions):
    torch.manual_seed(5)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(copy.deepcopy(base), LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1,
                                                           target_modules=targets))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, 0, 0.05)
    lora.install(model)
    model.train()
    report = None
    if regions:
        report = compiling.install(model, packed_rows=False, packed_lengths=False, packing=False,
                                   batch_size=2, method="sft", liger_rotary=False)
        assert report["active"], report
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, report


def _step(model, ids):
    torch.manual_seed(1)
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.loss.item(), grads


def test_regions_under_the_engines_checkpoint_train_on_their_own_masks():
    """float32 with tensor-core rounding off, LoRA dropout 0.1: the loss and every adapter gradient of compiled layers
    under the engine's checkpoint (inputs offloaded, replays without the down product) against
    uncompiled layers under torch's non-reentrant checkpoint, from the same seed. The two compute
    the same function with the same masks, so they agree to the compiler's rounding (about 1e-3
    of a gradient's largest element here); a mask or a product the replay got wrong moves a
    gradient by its own size."""
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Qwen3Config(vocab_size=257, hidden_size=256, intermediate_size=640,
                         num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=4,
                         head_dim=32, max_position_embeddings=256, tie_word_embeddings=False)
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(config).float().cuda()
    ids = torch.randint(0, 257, (2, 40), device="cuda")
    eager, _ = _model(base, regions=False)
    compiled, report = _model(base, regions=True)
    before = checkpoint.counts()
    loss, grads = _step(eager, ids)
    compiled_loss, compiled_grads = _step(compiled, ids)
    after = checkpoint.counts()
    assert abs(loss - compiled_loss) <= 1e-4 * abs(loss)
    assert set(grads) == set(compiled_grads)
    for name, gradient in grads.items():
        error = (compiled_grads[name] - gradient).abs().max()
        assert error <= 1e-2 * gradient.abs().max(), name
    running = report["running"]
    assert running["replays"] == running["down_skipped"] == 4
    assert after["offloaded"] - before["offloaded"] == 3  # every layer input but the last
    staging = checkpoint._staging(ids.device)
    assert all(buf is not None for buf in staging.buffers)  # both alternating staging slots reused
