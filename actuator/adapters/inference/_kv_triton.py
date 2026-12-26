"""The kernel that attends one query token over packed keys and values without unpacking them."""

import torch
import triton
import triton.language as tl

_BLOCKS = {16: 64, 32: 64, 64: 64, 128: 64, 256: 32}


@triton.jit
def _numbers(rows, live, BITS: tl.constexpr, BLOCK: tl.constexpr, SIZE: tl.constexpr):
    if BITS == 4:
        at = tl.arange(0, SIZE // 2)[None, :]
        pair = tl.load(rows + at, mask=live[:, None], other=0)
        codes = (pair[:, None, :] >> (tl.arange(0, 2) * 4)[None, :, None]) & 15
    else:
        at = tl.arange(0, SIZE // 8)[None, :]
        bit = tl.arange(0, 8)[None, None, :]
        ones = tl.load(rows + at, mask=live[:, None], other=0)
        twos = tl.load(rows + SIZE // 8 + at, mask=live[:, None], other=0)
        fours = tl.load(rows + SIZE // 4 + at, mask=live[:, None], other=0)
        codes = (ones[:, :, None] >> bit) & 1
        codes = codes | (((twos[:, :, None] >> bit) & 1) << 1)
        codes = codes | (((fours[:, :, None] >> bit) & 1) << 2)
    return tl.reshape(codes, (BLOCK, SIZE)).to(tl.float16)


@triton.jit
def _attend(
    query,
    packed,
    results,
    length,
    scale,
    GROUP: tl.constexpr,
    PAD: tl.constexpr,
    SIZE: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One softmax over the tokens of one split, for the GROUP query heads that share these keys.
    ZERO: tl.constexpr = (2**BITS - 1) / 2
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    splits = tl.num_programs(1)
    each = tl.cdiv(length, splits)
    start = split * each
    end = tl.minimum(start + each, length)
    heads = tl.arange(0, PAD)
    head = heads < GROUP
    size = tl.arange(0, SIZE)[None, :]
    keys, key_scale, key_center, values, value_scale, value_center = packed
    q = tl.load(query + (row * GROUP + heads[:, None]) * SIZE + size, mask=head[:, None], other=0.0)
    # Scaled to at most 1, a query fits float16 whatever its length.
    top = tl.maximum(tl.max(tl.abs(q), axis=1), 1e-20)
    q = (q / top[:, None]).to(tl.float16)
    shift = ZERO * tl.sum(q.to(tl.float32), axis=1)
    lift = (top * scale)[:, None]
    center = tl.load(key_center + row * SIZE + size)
    offset = tl.sum(q.to(tl.float32) * center, axis=1) * top * scale
    first = row * length
    best = tl.full([PAD], -float("inf"), dtype=tl.float32)
    total = tl.zeros([PAD], dtype=tl.float32)
    found = tl.zeros([PAD, SIZE], dtype=tl.float32)
    weight = tl.zeros([PAD], dtype=tl.float32)
    for at in range(start, end, BLOCK):
        token = at + tl.arange(0, BLOCK)
        live = token < end
        token = first + token
        place = token[:, None] * (SIZE * BITS // 8)
        k = _numbers(keys + place, live, BITS, BLOCK, SIZE)
        k_scale = tl.load(key_scale + token, mask=live, other=0.0).to(tl.float32)
        score = (tl.dot(q, tl.trans(k), out_dtype=tl.float32) - shift[:, None]) * lift
        score = tl.where(live[None, :], score * k_scale[None, :], -float("inf"))
        new = tl.maximum(best, tl.max(score, axis=1))
        has_valid = new > -float("inf")
        kept = tl.where(has_valid, tl.exp(best - new), 0.0)
        share = tl.where(has_valid[:, None], tl.exp(score - new[:, None]), 0.0)
        total = total * kept + tl.sum(share, axis=1)
        v = _numbers(values + place, live, BITS, BLOCK, SIZE)
        v_scale = tl.load(value_scale + token, mask=live, other=0.0).to(tl.float32)
        share = (share * v_scale[None, :]).to(tl.float16)
        found = found * kept[:, None] + tl.dot(share, v, out_dtype=tl.float32)
        weight = weight * kept + tl.sum(share.to(tl.float32), axis=1)
        best = new
    some = total > 0.0
    total = tl.where(some, total, 1.0)
    found = (found - ZERO * weight[:, None]) / total[:, None]
    found = found + tl.load(value_center + row * SIZE + size)
    place = (row * GROUP + heads) * splits + split
    out, share_log = results
    tl.store(out + place[:, None] * SIZE + size, found, mask=head[:, None])
    log = tl.where(some, best + tl.log(total) + offset, -float("inf"))
    tl.store(share_log + place, log, mask=head)


def fits(group: int, size: int) -> bool:
    return 16 <= size and size.bit_count() == 1 and max(16, group) * size <= 16384


def attend(query, keys, values, scale: float):
    """Each split's output and its log weight for a ``(rows * groups, sharing, size)`` query."""
    rows, group, size = query.shape
    length = keys.codes.shape[-2]
    splits = min(64, max(1, 256 // rows), -(-length // 256))
    out = query.new_empty(rows * group, splits, size)
    logs = query.new_empty(rows, group, splits)
    with torch.cuda.device(query.device):
        _attend[(rows, splits)](
            query,
            tuple(x for part in (keys, values) for x in (part.codes, part.scale, part.center)),
            (out, logs),
            length,
            scale,
            GROUP=group,
            PAD=max(16, 1 << (group - 1).bit_length()),
            SIZE=size,
            BITS=keys.bits,
            BLOCK=_BLOCKS.get(size, 16),
            num_warps=4,
            num_stages=2 if size <= 128 else 1,
        )
    return out, logs
