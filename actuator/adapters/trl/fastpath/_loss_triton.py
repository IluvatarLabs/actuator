"""Triton kernels of the fused loss, one row of logits per program."""

import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

BLOCK = 4096


@triton.jit
def _capped(raw, softcap, DO_SOFTCAP: tl.constexpr):
    if DO_SOFTCAP:
        return softcap * tanh(raw / softcap)
    return raw


@triton.jit
def _tempered(z, inv_temp, UNIT_TEMP: tl.constexpr):
    if UNIT_TEMP:
        return z
    return z * inv_temp


@triton.jit
def _grow(largest, total, z, block_largest):
    # One more block of a running log-sum-exp: log(total) + largest.
    grown = tl.maximum(largest, block_largest)
    return grown, total * tl.exp(largest - grown) + tl.sum(tl.exp(z - grown), 0)


@triton.jit
def _clear(base, vocab, BLOCK: tl.constexpr):
    for start in range(0, vocab, BLOCK):
        at = start + tl.arange(0, BLOCK)
        tl.store(base + at, tl.zeros([BLOCK], base.dtype.element_ty), mask=at < vocab)


@triton.jit(do_not_specialize=["first", "count"])
def cross_entropy_rows(
    logits, targets, inverse, out, first, count, stride, vocab, softcap, MODE: tl.constexpr
):
    # Per-row NLL, entropy, top-1 and mean logit; the logits become the gradient in place.
    BLOCK: tl.constexpr = MODE[0]
    DO_SOFTCAP: tl.constexpr = MODE[1]
    COMPUTE_GRAD: tl.constexpr = MODE[2]
    COMPUTE_ENTROPY: tl.constexpr = MODE[3]
    COMPUTE_MEAN_LOGIT: tl.constexpr = MODE[4]
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * stride
    position = first + row
    target = tl.load(targets + position)
    columns = tl.arange(0, BLOCK)
    if target == -100:
        if COMPUTE_GRAD:
            _clear(base, vocab, BLOCK)
        tl.store(out + position, 0.0)
        if COMPUTE_GRAD or COMPUTE_ENTROPY:
            tl.store(out + count + position, 0.0)
            tl.store(out + 2 * count + position, 0.0)
        if COMPUTE_MEAN_LOGIT:
            tl.store(out + 3 * count + position, 0.0)
    else:
        largest = float("-inf")
        total = 0.0
        best = 0
        z_sum = 0.0
        for start in range(0, vocab, BLOCK):
            at = start + columns
            inside = at < vocab
            raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
            z_val = _capped(raw, softcap, DO_SOFTCAP)
            if COMPUTE_MEAN_LOGIT:
                z_sum += tl.sum(tl.where(inside, z_val, 0.0), 0)
            z = tl.where(inside, z_val, float("-inf"))
            if COMPUTE_GRAD or COMPUTE_ENTROPY:
                block_largest, block_best = tl.max(z, 0, return_indices=True)
                best = tl.where(block_largest > largest, start + block_best, best)
            else:
                block_largest = tl.max(z, 0)
            largest, total = _grow(largest, total, z, block_largest)
        lse = largest + tl.log(total)
        picked = _capped(tl.load(base + target).to(tl.float32), softcap, DO_SOFTCAP)
        tl.store(out + position, lse - picked)
        if COMPUTE_MEAN_LOGIT:
            tl.store(out + 3 * count + position, z_sum / vocab)
        if COMPUTE_GRAD or COMPUTE_ENTROPY:
            scale = tl.load(inverse)
            entropy = 0.0
            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    t = tanh(raw / softcap)
                    z = softcap * t
                    d_cap = 1.0 - t * t
                else:
                    z = raw
                    d_cap = 1.0
                log_p = z - lse
                p = tl.exp(log_p)
                if COMPUTE_ENTROPY:
                    entropy += tl.sum(tl.where(inside & (p > 0.0), p * log_p, 0.0), 0)
                if COMPUTE_GRAD:
                    g = tl.where(at == target, p - 1.0, p) * d_cap * scale
                    tl.store(base + at, g.to(logits.dtype.element_ty), mask=inside)
            tl.store(out + count + position, -entropy)
            tl.store(out + 2 * count + position, (best == target).to(tl.float32))


@triton.jit(do_not_specialize=["first", "count"])
def cross_entropy_kl_rows(
    logits, marks, scales, out, first, count, strides, vocab, shaping, MODE: tl.constexpr
):
    # The same with a KL term to a second set of logits, at any temperature.
    BLOCK: tl.constexpr = MODE[0]
    DO_SOFTCAP: tl.constexpr = MODE[1]
    COMPUTE_GRAD: tl.constexpr = MODE[2]
    DO_CE: tl.constexpr = MODE[3]
    FORWARD_KL: tl.constexpr = MODE[4]
    UNIT_TEMP: tl.constexpr = MODE[5]
    targets, kl_mask = marks
    inv_temp, softcap = shaping
    row = tl.program_id(0).to(tl.int64)
    base_pol = logits[0] + row * strides[0]
    base_ref = logits[1] + row * strides[1]
    position = first + row
    columns = tl.arange(0, BLOCK)
    is_kl = tl.load(kl_mask + position) != 0
    is_ce = is_kl & False
    if DO_CE:
        target = tl.load(targets + position)
        is_ce = target != -100
    nll = tl.full((), 0.0, tl.float32)
    hit = nll
    entropy = nll
    kl_t = nll
    if is_ce | is_kl:
        m_pol = nll + float("-inf")
        d_pol = nll
        best = 0
        m_pol_t = m_pol
        d_pol_t = nll
        m_ref_t = m_pol
        d_ref_t = nll
        for start in range(0, vocab, BLOCK):
            at = start + columns
            inside = at < vocab
            raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
            z_p_raw = _capped(raw_p, softcap, DO_SOFTCAP)
            if DO_CE or UNIT_TEMP:
                z_p = tl.where(inside, z_p_raw, float("-inf"))
                if DO_CE:
                    blk_m, blk_best = tl.max(z_p, 0, return_indices=True)
                    best = tl.where(blk_m > m_pol, start + blk_best, best)
                else:
                    blk_m = tl.max(z_p, 0)
                m_pol, d_pol = _grow(m_pol, d_pol, z_p, blk_m)
            if not UNIT_TEMP:
                z_p_t = tl.where(inside, z_p_raw * inv_temp, float("-inf"))
                m_pol_t, d_pol_t = _grow(m_pol_t, d_pol_t, z_p_t, tl.max(z_p_t, 0))
            if is_kl:
                raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                z_r = _tempered(_capped(raw_r, softcap, DO_SOFTCAP), inv_temp, UNIT_TEMP)
                z_r = tl.where(inside, z_r, float("-inf"))
                m_ref_t, d_ref_t = _grow(m_ref_t, d_ref_t, z_r, tl.max(z_r, 0))

        lse_pol = (m_pol + tl.log(d_pol)) if (DO_CE or UNIT_TEMP) else entropy
        lse_pol_t = lse_pol if UNIT_TEMP else (m_pol_t + tl.log(d_pol_t))
        lse_ref_t = tl.where(is_kl, m_ref_t + tl.log(tl.where(is_kl, d_ref_t, 1.0)), 0.0)
        ce_scale = entropy
        if DO_CE:
            if is_ce:
                picked = tl.load(base_pol + target).to(tl.float32)
                nll = lse_pol - _capped(picked, softcap, DO_SOFTCAP)
                hit = (best == target).to(tl.float32)
            ce_scale = tl.where(is_ce, tl.load(scales[0]), 0.0)
        kl_scale = tl.where(is_kl, tl.load(scales[1]), 0.0)

        if not FORWARD_KL:
            if is_kl:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    inside = at < vocab
                    raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                    raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                    z_p = _tempered(_capped(raw_p, softcap, DO_SOFTCAP), inv_temp, UNIT_TEMP)
                    z_r = _tempered(_capped(raw_r, softcap, DO_SOFTCAP), inv_temp, UNIT_TEMP)
                    log_pt = z_p - lse_pol_t
                    log_qt = z_r - lse_ref_t
                    kl_t += tl.sum(tl.where(inside, tl.exp(log_pt) * (log_pt - log_qt), 0.0), 0)

        if COMPUTE_GRAD or DO_CE or FORWARD_KL:
            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    t_p = tanh(raw_p / softcap)
                    z_p_raw = softcap * t_p
                    d_cap = 1.0 - t_p * t_p
                else:
                    z_p_raw = raw_p
                    d_cap = 1.0
                g = tl.zeros([BLOCK], tl.float32)
                if DO_CE:
                    log_p = z_p_raw - lse_pol
                    p = tl.exp(log_p)
                    if is_ce:
                        entropy += tl.sum(tl.where(inside, p * log_p, 0.0), 0)
                        if COMPUTE_GRAD:
                            g += tl.where(at == target, p - 1.0, p) * ce_scale
                if is_kl:
                    raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                    z_r = _tempered(_capped(raw_r, softcap, DO_SOFTCAP), inv_temp, UNIT_TEMP)
                    log_pt = _tempered(z_p_raw, inv_temp, UNIT_TEMP) - lse_pol_t
                    log_qt = z_r - lse_ref_t
                    p_t = p if (DO_CE and UNIT_TEMP) else tl.exp(log_pt)
                    if FORWARD_KL:
                        q_t = tl.exp(log_qt)
                        kl_t += tl.sum(tl.where(inside, q_t * (log_qt - log_pt), 0.0), 0)
                        g += (p_t - q_t) * kl_scale
                    else:
                        g += p_t * ((log_pt - log_qt) - kl_t) * kl_scale
                if COMPUTE_GRAD:
                    grad = (g * d_cap).to(logits[0].dtype.element_ty)
                    tl.store(base_pol + at, grad, mask=inside)
    elif COMPUTE_GRAD:
        _clear(base_pol, vocab, BLOCK)
    tl.store(out + position, nll)
    tl.store(out + position + count, -entropy)
    tl.store(out + position + 2 * count, hit)
    tl.store(out + position + 3 * count, kl_t)
