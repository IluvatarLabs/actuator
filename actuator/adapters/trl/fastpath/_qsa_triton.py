"""Triton kernels for attention in which each query reads its own list of key and value rows.

A program computes one query position for the group of query heads that shares a key-value head.
States are (batch, head, position, size) with strides given for the first three.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def query_rows(state, steps, GROUP: tl.constexpr, PAD: tl.constexpr):
    head = tl.program_id(1).to(tl.int64) * GROUP + tl.arange(0, PAD).to(tl.int64)
    position = tl.program_id(0).to(tl.int64) * steps[2]
    return state + tl.program_id(2).to(tl.int64) * steps[0] + head * steps[1] + position


@triton.jit
def shared_rows(state, steps, row):
    head = tl.program_id(1).to(tl.int64) * steps[1]
    return state + tl.program_id(2).to(tl.int64) * steps[0] + head + row * steps[2]


@triton.jit
def listed(index, steps, start, count, length, BLOCK: tl.constexpr):
    # One block of a query's list, in which -1 and rows past the end stand for no row.
    at = start + tl.arange(0, BLOCK).to(tl.int64)
    line = index + tl.program_id(2).to(tl.int64) * steps[0]
    line += tl.program_id(0).to(tl.int64) * steps[1]
    row = tl.load(line + at * steps[2], mask=at < count, other=-1).to(tl.int64)
    valid = (at < count) & (row >= 0) & (row < length)
    return valid, tl.where(valid, row, tl.zeros([], dtype=tl.int64))


@triton.jit(do_not_specialize=["strides", "sizes"])
def attend(tensors, strides, sizes, scale, SHAPE: tl.constexpr, PRECISION: tl.constexpr):
    GROUP: tl.constexpr = SHAPE[0]
    PAD: tl.constexpr = SHAPE[1]
    SIZE: tl.constexpr = SHAPE[2]
    SIZE_PAD: tl.constexpr = SHAPE[3]
    BLOCK: tl.constexpr = SHAPE[4]
    query, key, value, index, output, logsum = tensors
    length, count = sizes
    offset = tl.arange(0, SIZE_PAD).to(tl.int64)[None, :]
    in_group = tl.arange(0, PAD) < GROUP
    in_query = in_group[:, None] & (offset < SIZE)
    q = tl.load(
        query_rows(query, strides[0], GROUP, PAD)[:, None] + offset, mask=in_query, other=0.0
    )

    top = tl.full([PAD], float("-inf"), dtype=tl.float32)
    total = tl.zeros([PAD], dtype=tl.float32)
    acc = tl.zeros([PAD, SIZE_PAD], dtype=tl.float32)
    for start in range(0, count, BLOCK):
        valid, row = listed(index, strides[3], start, count, length, BLOCK)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            in_row = valid[:, None] & (offset < SIZE)
            k_at = shared_rows(key, strides[1], row)[:, None] + offset
            k = tl.load(k_at, mask=in_row, other=0.0)
            score = tl.dot(q, tl.trans(k), input_precision=PRECISION) * scale
            score = tl.where(valid[None, :], score, float("-inf"))
            higher = tl.maximum(top, tl.max(score, axis=1))
            finite = tl.where(higher > float("-inf"), higher, 0.0)
            decay = tl.exp(top - finite)
            p = tl.where(valid[None, :], tl.exp(score - finite[:, None]), 0.0)
            total = total * decay + tl.sum(p, axis=1)
            acc = acc * decay[:, None]
            v_at = shared_rows(value, strides[2], row)[:, None] + offset
            v = tl.load(v_at, mask=in_row, other=0.0)
            acc += tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
            top = higher

    # A query with no valid row gets zeros and a finite logsumexp.
    some = total > 0.0
    total = tl.where(some, total, 1.0)
    out = (acc * tl.where(some, 1.0 / total, 0.0)[:, None]).to(output.dtype.element_ty)
    tl.store(query_rows(output, strides[4], GROUP, PAD)[:, None] + offset, out, mask=in_query)
    lse = tl.where(some, top + tl.log(total), 0.0)
    tl.store(query_rows(logsum, strides[5], GROUP, PAD), lse, mask=in_group)


@triton.jit(do_not_specialize=["strides", "sizes"])
def attend_backward(
    tensors,
    strides,
    sizes,
    scale,
    SHAPE: tl.constexpr,
    PRECISION: tl.constexpr,
    NEEDS: tl.constexpr,
):
    GROUP: tl.constexpr = SHAPE[0]
    PAD: tl.constexpr = SHAPE[1]
    SIZE: tl.constexpr = SHAPE[2]
    SIZE_PAD: tl.constexpr = SHAPE[3]
    BLOCK: tl.constexpr = SHAPE[4]
    query, key, value, index, output, logsum, upstream, d_query, d_key, d_value = tensors
    length, count = sizes
    offset = tl.arange(0, SIZE_PAD).to(tl.int64)[None, :]
    in_group = tl.arange(0, PAD) < GROUP
    in_query = in_group[:, None] & (offset < SIZE)
    q = tl.load(
        query_rows(query, strides[0], GROUP, PAD)[:, None] + offset, mask=in_query, other=0.0
    )
    out_at = query_rows(output, strides[4], GROUP, PAD)[:, None] + offset
    out = tl.load(out_at, mask=in_query, other=0.0)
    up_at = query_rows(upstream, strides[6], GROUP, PAD)[:, None] + offset
    up = tl.load(up_at, mask=in_query, other=0.0)
    lse = tl.load(query_rows(logsum, strides[5], GROUP, PAD), mask=in_group, other=0.0)
    delta = tl.sum(up.to(tl.float32) * out.to(tl.float32), axis=1)
    acc = tl.zeros([PAD, SIZE_PAD], dtype=tl.float32)
    for start in range(0, count, BLOCK):
        valid, row = listed(index, strides[3], start, count, length, BLOCK)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            in_row = valid[:, None] & (offset < SIZE)
            k_at = shared_rows(key, strides[1], row)[:, None] + offset
            v_at = shared_rows(value, strides[2], row)[:, None] + offset
            k = tl.load(k_at, mask=in_row, other=0.0)
            v = tl.load(v_at, mask=in_row, other=0.0)
            score = tl.dot(q, tl.trans(k), input_precision=PRECISION) * scale
            score = tl.where(valid[None, :], score, float("-inf"))
            seen = valid[None, :] & in_group[:, None]
            p = tl.where(seen, tl.exp(score - lse[:, None]), 0.0)
            d_score = p * (tl.dot(up, tl.trans(v), input_precision=PRECISION) - delta[:, None])
            if NEEDS[0]:
                acc += tl.dot(d_score.to(k.dtype), k, input_precision=PRECISION)
            if NEEDS[2]:
                d_v = tl.dot(tl.trans(p.to(up.dtype)), up, input_precision=PRECISION)
                d_at = shared_rows(d_value, strides[9], row)[:, None] + offset
                tl.atomic_add(d_at, d_v, mask=in_row, sem="relaxed")
            if NEEDS[1]:
                d_k = tl.dot(tl.trans(d_score.to(q.dtype)), q, input_precision=PRECISION) * scale
                d_at = shared_rows(d_key, strides[8], row)[:, None] + offset
                tl.atomic_add(d_at, d_k, mask=in_row, sem="relaxed")
    if NEEDS[0]:
        d_q = (acc * scale).to(d_query.dtype.element_ty)
        d_at = query_rows(d_query, strides[7], GROUP, PAD)[:, None] + offset
        tl.store(d_at, d_q, mask=in_query)
