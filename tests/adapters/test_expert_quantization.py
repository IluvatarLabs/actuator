"""Under ``quantization: nf4`` a mixture-of-experts model's expert weights are held in 4 bits.

transformers holds a fused-expert model's experts as stacked 3-D parameters, which bitsandbytes'
loader leaves in 16 bits; the appliance wraps transformers' per-tensor setter for the load, so each
is held in NF4 the moment it is set (``appliance._experts_in_4bit``). The failure no review can
see: the wrapper stops firing (transformers sets the tensor another way) and the experts quietly
stay in 16 bits, the memory a QLoRA run is chosen for gone. A small MoE checkpoint is written and
loaded through transformers' own loader (its per-expert tensors merged into the stacked ones as a
real checkpoint's are), and the experts must be held in 4 bits. Needs a CUDA device and
bitsandbytes, and skips without them.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl", reason="the TRL adapter needs the trl extra")
pytest.importorskip("bitsandbytes", reason="bitsandbytes is not installed")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

from bitsandbytes.nn.parametrize import Bnb4bitParametrization  # noqa: E402
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Qwen3MoeConfig  # noqa: E402

from actuator.adapters.trl.appliance import _experts_in_4bit, experts_held  # noqa: E402


def test_experts_load_held_in_4bit(tmp_path):
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    nf4 = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    with _experts_in_4bit():
        model = AutoModelForCausalLM.from_pretrained(
            tmp_path, dtype=torch.bfloat16, quantization_config=nf4
        )

    assert experts_held(model) == (4, 4)  # two layers, each gate_up_proj and down_proj
    experts = model.model.layers[0].mlp.experts
    for name in ("gate_up_proj", "down_proj"):
        (step,) = experts.parametrizations[name]
        stored = experts.parametrizations[name].original
        assert isinstance(step, Bnb4bitParametrization)
        assert stored.dtype == torch.uint8 and stored.numel() * 2 == step.quant_state.shape.numel()
