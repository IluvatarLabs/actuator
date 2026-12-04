"""The one-launch NF4 decode returns bitsandbytes' own weight, bit for bit.

Every QLoRA run on Actuator's own engine trains through the weight ``nf4.dequantize`` returns: a
weight that differs from bitsandbytes' by one bit trains a different model, silently, and no review
can see it. Needs a CUDA device, bitsandbytes and Triton, and skips without them.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl", reason="the TRL adapter needs the trl extra")
bitsandbytes = pytest.importorskip("bitsandbytes", reason="bitsandbytes is not installed")
pytest.importorskip("triton", reason="Triton is not installed")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

from actuator.adapters.trl.fastpath import nf4  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=str)
@pytest.mark.parametrize("double_quant", [False, True], ids=["single", "double"])
def test_decoded_weight_is_bitsandbytes_weight_bit_for_bit(double_quant, dtype):
    torch.manual_seed(0)
    # 129 x 257 weights: an odd count, so the last byte holds one code; 519 blocks of 64, the last
    # holding one weight; several programs of the kernel and, double-quantized, three second-level
    # blocks of 256 blocks.
    layer = bitsandbytes.nn.Linear4bit(
        257, 129, bias=False, quant_type="nf4", compress_statistics=double_quant
    )
    layer.weight = bitsandbytes.nn.Params4bit(
        torch.randn(129, 257, dtype=dtype),
        requires_grad=False,
        quant_type="nf4",
        compress_statistics=double_quant,
    ).cuda()

    report = nf4.install(torch.nn.Sequential(layer))
    got = nf4.dequantize(layer)
    expected = bitsandbytes.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state)

    assert report["active"] and report["modules"] == 1, report
    assert got._base is not None, "the weight did not come from the shared buffer"
    assert got.dtype == expected.dtype == dtype
    assert got.shape == expected.shape
    assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
