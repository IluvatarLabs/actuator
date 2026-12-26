"""The Triton kernel that decodes bitsandbytes' NF4 blocks, and its operation for torch.compile."""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice


@triton.jit
def decode_nf4(
    packed,
    absmax,
    absmax2,
    code2,
    offset,
    code,
    out,
    numel,
    BLOCKSIZE: tl.constexpr,
    BLOCKSIZE2: tl.constexpr,
):
    # BLOCKSIZE2 is 0 where the scales are not quantized themselves.
    BLOCKS: tl.constexpr = 4096 // BLOCKSIZE
    block = tl.program_id(0).to(tl.int64) * BLOCKS + tl.arange(0, BLOCKS)
    live = block < (numel + BLOCKSIZE - 1) // BLOCKSIZE
    if BLOCKSIZE2 > 0:
        index = tl.load(absmax + block, mask=live, other=0).to(tl.int32)
        scale = libdevice.mul_rn(
            tl.load(code2 + index),
            tl.load(absmax2 + block // BLOCKSIZE2, mask=live, other=0.0),
        )
        scale = scale + tl.load(offset)
    else:
        scale = tl.load(absmax + block, mask=live, other=0.0)
    byte_at = block[:, None] * (BLOCKSIZE // 2) + tl.arange(0, BLOCKSIZE // 2)[None, :]
    byte = tl.load(packed + byte_at, mask=byte_at < (numel + 1) // 2, other=0)
    high = libdevice.mul_rn(tl.load(code + (byte >> 4).to(tl.int32)), scale[:, None])
    low = libdevice.mul_rn(tl.load(code + (byte & 15).to(tl.int32)), scale[:, None])
    weight_at = block[:, None] * BLOCKSIZE + tl.arange(0, BLOCKSIZE)[None, :]
    weights = tl.interleave(high, low).to(out.dtype.element_ty)
    tl.store(out + weight_at, weights, mask=weight_at < numel)


def launch(kernel, tensors, out, blocksize, blocksize2, **options):
    numel = out.numel()
    blocks = 4096 // blocksize  # as in the kernel
    count = (numel + blocksize - 1) // blocksize
    kernel[((count + blocks - 1) // blocks,)](
        *tensors,
        out,
        numel,
        BLOCKSIZE=blocksize,
        BLOCKSIZE2=blocksize2,
        num_warps=4,
        **options,
    )
    return out


@triton_op("actuator::decode_nf4", mutates_args=())
def operation(
    packed: torch.Tensor,
    absmax: torch.Tensor,
    absmax2: torch.Tensor,
    code2: torch.Tensor,
    offset: torch.Tensor,
    code: torch.Tensor,
    shape: list[int],
    dtype: torch.dtype,
    blocksize: int,
    blocksize2: int,
) -> torch.Tensor:
    tensors = (packed, absmax, absmax2, code2, offset, code)
    out = torch.empty(shape, dtype=dtype, device=packed.device)
    return launch(wrap_triton(decode_nf4), tensors, out, blocksize, blocksize2)
