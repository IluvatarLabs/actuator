"""A mixture-of-experts block computed from its expert stacks kept in MXFP4, as stored.

A checkpoint stored in MXFP4 (gpt-oss) holds each layer's experts as packed 4-bit floating-point
codes with a shared power-of-two scale per 32 values (the OCP microscaling format: e2m1 codes,
e8m0 scales). Unpacked to bfloat16 such a stack is nearly four times larger, and a product that
reads it unpacked reads that many more bytes. :func:`linear` multiplies by the packed stack: a
grouped matrix product, one Triton kernel, that decodes the codes of each tile inside its main
loop, so no unpacked copy of any expert ever exists. Its backward gives the input's gradient by the
same kernel reading the stack the other way; the packed base is frozen and gets none.
:func:`install` gives each gpt-oss experts module kept packed a forward that computes the whole
block with it, as transformers computes the block from the unpacked weights.

The stored layout (transformers 5.15.1 ``integrations/mxfp4.py:349-364``, and the checkpoint's own
tensors): for a projection with ``R`` outputs and ``C = 32 G`` inputs, ``blocks`` is uint8
``(E, R, G, 16)`` and ``scales`` is uint8 ``(E, R, G)``; ``gate_up_proj`` has ``R = 2 I`` and
``C = H``, ``down_proj`` has ``R = H`` and ``C = I`` (gpt-oss-20b: ``E = 32``, ``H = I = 2880``).
Packed row ``r`` of expert ``e`` holds the ``C`` inputs' weights of output ``r``. transformers'
decode (``_convert_moe_packed_tensors``, ``:257-313``) gives value ``2 j`` of a row the low half of
byte ``j`` and value ``2 j + 1`` the high half, maps each half through its table of the sixteen
e2m1 values (``:29-46``), multiplies by ``2 ** (scale - 127)`` (``torch.ldexp``) for the
32 values of each scale, and transposes the result to ``(E, C, R)``, the parameter the experts'
forward multiplies by: ``y = x @ W[e]`` with ``W[e] = P[e]^T``. So the forward of either projection
is ``x @ P[e]^T`` and its input's gradient ``dY @ P[e]``.

Design of the packed MXFP4 grouped-GEMM path:

- The kernel (:func:`_kernel`) takes the rows sorted by expert and the count of rows per expert.
  Each program locates its expert and row tile from the counts on device with no host sync; the
  grid covers every expert's last partial tile, and experts with zero rows launch no tile.
- The inner-loop decode selects the fastest bit-exact decode per device on first use
  (:func:`_decode_mode`, verified over all 65,536 ``(byte, scale)`` pairs against the plain
  Triton decode): hardware ``cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0`` for ``x @ P^T`` on sm_120+,
  inline PTX ``fma.rn.bf16x2`` for ``dY @ P`` and sm_80..sm_110, and plain Triton elsewhere.
- Tile sizes are selected by rows per expert (:func:`_pick_config`).
- The autograd function (:class:`_GroupedMM`) computes forward ``x @ P[e]^T`` and input backward
  ``dY @ P[e]``. Packed weight stacks are stored on the context rather than saved tensors so
  activation checkpoint offloading never copies them; no-grad calls invoke the kernel directly.
- The module forward (:func:`_forward`) mirrors transformers' grouped-MM MoE implementation
  (sort/counts, bf16 input cast, bias add, gated activation, routing weights, scatter-sum),
  replacing dense ``grouped_mm`` over unpacked weights with the packed kernel.
- The adapter on the experts (PEFT's ``target_parameters`` on ``gate_up_proj`` and ``down_proj``):
  PEFT's parameter wrapper attaches low-rank factors instead of mutating packed storage, and
  :func:`_forward` applies them alongside the packed kernel.
  (``methods._packed_param_wrapper``), as ``<parameter>_lora = (lhs, rhs, scaling)``, PEFT's own
  ``get_delta_factors`` (``layer.py:2525-2542``): the update is ``scaling * lhs @ rhs``, ``lhs``
  ``(E, in, r)`` and ``rhs`` ``(E, r, out)``, for a stack stored ``(E, in, out)`` as gpt-oss's
  experts declare (``is_transposed``, ``layer.py:2436-2440``). The forward adds its term beside the
  packed base, ``scaling * (x @ lhs[e]) @ rhs[e]``, before the bias, as the reference adds the
  separated term (``moe_utils.py:5553-5599``, ``:5738-5767``). Off sm_90 and sm_100
  ``torch._grouped_mm`` copies the offsets to the host and loops per expert, so on sm_80+ CUDA
  :func:`_lora_term` computes both skinny rank-``r`` products and their weight gradients in Triton
  grouped kernels with no host transfer (``temporary_patches/moe_grouped_fp16.py:76-225``,
  ``:374-415``; ``moe_utils.py:512-525``), falling back to transformers' ``_grouped_mm`` elsewhere.
  ``None`` in a slot adds nothing.

What the reference has that this module leaves out, each with its reason: its split tiles and
sm_100 tile table (``:400-430``), which it does not use on the GPUs these tiles are for; its
one-row-per-program kernel for fewer rows than half the experts (``:337-374``, ``:535-549``), which
serves generation, not training; its switch to an unpacked product above 192 rows per expert
(``moe_utils.py:1634-1647``), whose threshold was measured on an sm_100 GPU; and its operation for
compiled regions (``mxfp4_gemm.py:608-672``), since no compiled region holds a gpt-oss layer here.

:func:`install` finds every compatible MoE experts module whose two stacks are kept packed
(``loading.is_packed_mxfp4``) by structural traits (``num_experts``, packed ``gate_up_proj`` and
``down_proj``, and a gated activation) and gives it :func:`_forward`, since transformers' own
forward cannot read a packed parameter. Before it switches any, it proves the kernel on the first
module's own stacks, as ``nf4.install`` proves its kernel (:func:`prove`): the kernel's products, both ways,
against transformers' decode followed by a float32 product, within the reference's tolerance
(``mxfp4_gemm.py:731-750``). Proved, the forward multiplies by the packed stacks; not proved (a
kernel that cannot build or run here, or a product outside the tolerance, which stays this
process's answer), it unpacks each stack on every call (the parameter's ``dequantize``,
transformers' own decode) and multiplies by transformers' own grouped product, the reference's
fallback (``moe_utils.py:1673-1677``), and the report says why. A projection whose stack was
merged (a 16-bit parameter in its place, ``methods._packed_param_wrapper``) is multiplied the
same way. The forward runs with or without gradients (training, evaluation, generation); it is
eager code, and no compiled region holds a gpt-oss layer here.

torch is imported at the top, as every part module imports it; triton only inside :func:`_kernel`,
so this module imports on a machine with no CUDA or triton (the package's documentation).
"""

from __future__ import annotations

import types
from typing import Any

import torch

from actuator.errors import ActuatorDefect

__all__ = ["install", "install_dense", "linear", "multiply", "prove"]

_PROJECTIONS = ("gate_up_proj", "down_proj")

_PACKED = "actuator_mxfp4_packed"
"""The attribute :func:`install` sets on each experts module it switched: whether its forward
multiplies by the packed stacks (the proof passed) or unpacks them per call."""

_DENSE = "actuator_dense_experts"
"""The attribute :func:`install_dense` sets on each dense 16-bit experts module whose LoRA
``ParamWrapper`` wrappers pass separated factors instead of folding a dense delta stack."""

_KERNEL: Any = None
"""The Triton MXFP4 grouped kernel, built on first use."""

_PROBE_KERNEL: Any = None
"""The Triton kernel that verifies the PTX decodes bit for bit over all 65,536 (byte, scale) pairs."""

_DECODE_MODES: dict[int, int] = {}
"""Per-device verified decode mode: 0 plain Triton, 1 inline PTX FMA, 2 Blackwell hardware convert."""

_GROUPED_KERNELS: tuple[Any, Any] | None = None
"""The Triton bf16/fp16 grouped GEMM and weight-gradient kernels for the adapter term."""

_GROUPED_OK: dict[int, bool] = {}
"""Per-device result of probing the Triton grouped adapter kernels."""

_SMEM_LIMIT: dict[int, int] = {}
"""Per-device opt-in shared memory per block, in bytes."""

_REFUSAL: str | None = None
"""Why the multiply does not run in this process, once :func:`prove` found it; every later call
returns it."""

_TOLERANCE = 2e-2
"""The reference's probe tolerance, relative and as a share of the largest value
(``mxfp4_gemm.py:747-750``)."""


def multiply(x: Any, blocks: Any, scales: Any, counts: Any, transpose: bool) -> Any:
    """The grouped product of ``x`` with a packed stack: ``x @ P[e]^T`` where ``transpose`` (the
    projection's forward), ``x @ P[e]`` where not (its input's gradient), no autograd.

    ``x`` is bfloat16 ``(rows, C)`` or ``(rows, R)``, its rows sorted by expert; ``counts`` is int32
    ``(E,)`` on ``x``'s device, the rows of each expert in that order, summing to ``rows``;
    ``blocks`` and ``scales`` are the stored ``(E, R, G, 16)`` and ``(E, R, G)`` uint8 tensors,
    contiguous, on the same CUDA device. Returns a new bfloat16 ``(rows, R)`` or ``(rows, C)``.
    Rows past the counts' sum are not written, as torch's ``grouped_mm`` leaves rows past its last
    offset."""
    _check(x, blocks, scales, counts, transpose)
    experts, outputs, groups, _ = blocks.shape
    rows, inner = x.shape
    columns = outputs if transpose else groups * 32
    out = torch.empty((rows, columns), dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    if x.stride(-1) != 1:
        x = x.contiguous()
    block_m, block_n, block_k, warps, stages = _tiles(rows, experts, transpose)
    mode = _decode_mode(x.device)
    decode_mode = mode if transpose else min(mode, 1)
    grid = (-(-rows // block_m) + min(experts, rows), -(-columns // block_n))
    with torch.cuda.device(x.device):
        _kernel()[grid](
            x,
            blocks,
            scales,
            out,
            counts,
            experts,
            outputs,
            groups,
            inner,
            columns,
            x.stride(0),
            out.stride(0),
            TRANSPOSE=transpose,
            EXPERTS=1 << (experts - 1).bit_length(),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            DECODE=decode_mode,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=decode_mode > 0,
        )
    return out


def _check(x: Any, blocks: Any, scales: Any, counts: Any, transpose: bool) -> None:
    """Refuse operands :func:`multiply` would read wrongly, naming what is wrong (a caller's
    defect)."""
    problems = []
    stored = tuple(blocks.shape[:-1])
    if blocks.dtype != torch.uint8 or blocks.dim() != 4 or blocks.shape[-1] != 16:
        problems.append(f"blocks {blocks.dtype} {tuple(blocks.shape)}, not uint8 (E, R, G, 16)")
    elif scales.dtype != torch.uint8 or tuple(scales.shape) != stored:
        problems.append(f"scales {scales.dtype} {tuple(scales.shape)}, not uint8 {stored}")
    elif not (blocks.is_contiguous() and scales.is_contiguous()):
        problems.append("blocks or scales that are not contiguous")
    else:
        inner = blocks.shape[2] * 32 if transpose else blocks.shape[1]
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != inner:
            problems.append(f"x {x.dtype} {tuple(x.shape)}, not bfloat16 (rows, {inner})")
        if counts.dtype != torch.int32 or tuple(counts.shape) != (blocks.shape[0],):
            problems.append(
                f"counts {counts.dtype} {tuple(counts.shape)}, not int32 ({blocks.shape[0]},)"
            )
    devices = {t.device for t in (x, blocks, scales, counts)}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        problems.append(f"operands on {sorted(map(str, devices))}, not one CUDA device")
    if problems:
        raise ActuatorDefect(f"the packed MXFP4 multiply was given {'; '.join(problems)}")


def _tiles(rows: int, experts: int, transpose: bool) -> tuple[int, int, int, int, int]:
    """``(BLOCK_M, BLOCK_N, BLOCK_K, warps, stages)``: the reference's table for GPUs other than
    sm_100, by rows per expert (``mxfp4_gemm.py:403-406``)."""
    per_expert = rows / max(experts, 1)
    if transpose:
        return (16, 64, 128, 4, 4) if per_expert <= 64 else (64, 128, 64, 4, 3)
    return (32, 128, 64, 4, 3) if per_expert <= 32 else (64, 128, 64, 4, 3)


def _decode_mode(device: Any) -> int:
    """Verified MXFP4 decode mode for ``device``: 2 for Blackwell hardware e2m1 convert, 1 for
    inline PTX bf16x2 FMA on sm_80+ NVIDIA CUDA, 0 for plain Triton (``mxfp4_gemm.py:470-532``)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DECODE_MODES.get(index)
    if cached is not None:
        return cached
    if torch.version.hip is not None or torch.cuda.get_device_capability(index) < (8, 0):
        _DECODE_MODES[index] = 0
        return 0
    _kernel()
    mode = 0
    try:
        dev = torch.device("cuda", index)
        rows = torch.arange(65536, device=dev)
        blocks = (rows % 256).to(torch.uint8)[:, None].expand(65536, 16).contiguous()
        scales = (rows // 256).to(torch.uint8)
        ref = torch.empty((65536, 32), dtype=torch.bfloat16, device=dev)
        got = torch.empty((65536, 32), dtype=torch.bfloat16, device=dev)
        with torch.cuda.device(dev):
            _PROBE_KERNEL[(1024,)](blocks, scales, ref, MODE=0)
            _PROBE_KERNEL[(1024,)](blocks, scales, got, MODE=1, enable_fp_fusion=True)
            if torch.equal(got.view(torch.int16), ref.view(torch.int16)):
                mode = 1
                if torch.cuda.get_device_capability(index)[0] >= 12:
                    try:
                        _PROBE_KERNEL[(1024,)](blocks, scales, got, MODE=2, enable_fp_fusion=True)
                        if torch.equal(got.view(torch.int16), ref.view(torch.int16)):
                            mode = 2
                    except Exception:  # noqa: BLE001 - ptxas without PTX 9.2 keeps mode 1
                        mode = 1
    except Exception:  # noqa: BLE001 - any probe failure keeps plain Triton decode
        mode = 0
    _DECODE_MODES[index] = mode
    return mode


def _kernel() -> Any:
    """The grouped MXFP4 kernel (Triton) and its decode probe, defined on first use so this module
    imports without Triton."""
    global _KERNEL, _PROBE_KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def code_bits(nibble):
            # An e2m1 code (sign, two exponent bits, one mantissa bit) as the bits of the same
            # value in bfloat16: exponent field moved up by 126; the code for 0.5, whose exponent
            # field is 0, written as 0.5 (0x3F00); zero as zero; the sign in the top bit.
            magnitude = nibble & 7
            bits = tl.where(magnitude > 1, (magnitude << 6) + 16128, magnitude * 16128)
            return (bits | ((nibble & 8) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast=True)

        @triton.jit
        def decode(packed, exponent, ROWS: tl.constexpr, COLS: tl.constexpr):
            # packed: (ROWS, COLS // 2) bytes, exponent: (ROWS, COLS // 32) e8m0 scales, both
            # int32. Value 2j of a row is byte j's low half, 2j + 1 its high half; each 32 values
            # share a scale, 2 ** (scale - 127), applied as 2 ** (clamped - 127) and an exact
            # 0.5 or 2 for the scales 0 and 255.
            values = tl.join(code_bits(packed & 15), code_bits(packed >> 4))
            values = tl.reshape(values, (ROWS, COLS // 32, 32))
            clamped = tl.minimum(tl.maximum(exponent, 1), 254)
            factor = (clamped << 7).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            edge = tl.where(exponent == 0, 0.5, tl.where(exponent == 255, 2.0, 1.0))
            values = values * factor[:, :, None] * edge.to(tl.bfloat16)[:, :, None]
            return tl.reshape(values, (ROWS, COLS))

        @triton.jit
        def decode_asm(packed, scale):
            # Inline-PTX bf16x2 FMA decode on sm_80+ CUDA (mxfp4_gemm.py:67-121): packed and scale
            # arrive as uint8; 4 consecutive bytes share one scale and pack into one 32-bit lane.
            R: tl.constexpr = packed.shape[0]
            CB: tl.constexpr = packed.shape[1]
            CG: tl.constexpr = scale.shape[1]
            sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CG, 16)), (R, CB))
            lo, hi = tl.inline_asm_elementwise(
                asm="""
                {
                .reg .b32 t, u, s, f, g, z;
                and.b32 s, $5, 0xFF;
                min.u32 f, s, 128;
                add.u32 f, f, 126;
                shl.b32 f, f, 7;
                prmt.b32 f, f, 0, 0x1010;
                max.u32 g, s, 128;
                sub.u32 g, g, 1;
                shl.b32 g, g, 7;
                prmt.b32 g, g, 0, 0x1010;
                mov.b32 z, 0x80008000;
                prmt.b32 t, $4, 0, 0x4140;
                and.b32 u, t, 0x00070007;
                shl.b32 u, u, 6;
                and.b32 $0, t, 0x00080008;
                shl.b32 $0, $0, 12;
                or.b32 $0, $0, u;
                fma.rn.bf16x2 $0, $0, f, z;
                fma.rn.bf16x2 $0, $0, g, z;
                and.b32 u, t, 0x00700070;
                shl.b32 u, u, 2;
                and.b32 $2, t, 0x00800080;
                shl.b32 $2, $2, 8;
                or.b32 $2, $2, u;
                fma.rn.bf16x2 $2, $2, f, z;
                fma.rn.bf16x2 $2, $2, g, z;
                prmt.b32 t, $4, 0, 0x4342;
                and.b32 u, t, 0x00070007;
                shl.b32 u, u, 6;
                and.b32 $1, t, 0x00080008;
                shl.b32 $1, $1, 12;
                or.b32 $1, $1, u;
                fma.rn.bf16x2 $1, $1, f, z;
                fma.rn.bf16x2 $1, $1, g, z;
                and.b32 u, t, 0x00700070;
                shl.b32 u, u, 2;
                and.b32 $3, t, 0x00800080;
                shl.b32 $3, $3, 8;
                or.b32 $3, $3, u;
                fma.rn.bf16x2 $3, $3, f, z;
                fma.rn.bf16x2 $3, $3, g, z;
                }
                """,
                constraints="=r,=r,=r,=r,r,r",
                args=[packed, sc],
                dtype=(tl.bfloat16, tl.bfloat16),
                is_pure=True,
                pack=4,
            )
            return tl.reshape(tl.join(lo, hi), (R, CB * 2))

        @triton.jit
        def decode_cvt(packed, scale):
            # Blackwell hardware convert (PTX 9.2 cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0,
            # mxfp4_gemm.py:124-173): scale 255 decodes at 254 and doubles to match 2^128.
            R: tl.constexpr = packed.shape[0]
            CB: tl.constexpr = packed.shape[1]
            CG: tl.constexpr = scale.shape[1]
            sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CG, 16)), (R, CB))
            lo, hi = tl.inline_asm_elementwise(
                asm="""
                {
                .reg .b32 s, t1, t2, t3, c0, c1, c2, c3, z, two;
                .reg .b16 s2, h0, h1, h2, h3;
                .reg .b8 q0, q1, q2, q3;
                .reg .pred p;
                and.b32 s, $5, 0xFF;
                setp.eq.u32 p, s, 255;
                min.u32 s, s, 254;
                prmt.b32 s, s, 0, 0x0000;
                cvt.u16.u32 s2, s;
                shr.b32 t1, $4, 8;
                shr.b32 t2, $4, 16;
                shr.b32 t3, $4, 24;
                cvt.u16.u32 h0, $4;
                cvt.u16.u32 h1, t1;
                cvt.u16.u32 h2, t2;
                cvt.u16.u32 h3, t3;
                cvt.u8.u16 q0, h0;
                cvt.u8.u16 q1, h1;
                cvt.u8.u16 q2, h2;
                cvt.u8.u16 q3, h3;
                cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c0, q0, s2;
                cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c1, q1, s2;
                cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c2, q2, s2;
                cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c3, q3, s2;
                prmt.b32 $0, c0, c1, 0x5410;
                prmt.b32 $2, c0, c1, 0x7632;
                prmt.b32 $1, c2, c3, 0x5410;
                prmt.b32 $3, c2, c3, 0x7632;
                mov.b32 z, 0x80008000;
                mov.b32 two, 0x40004000;
                @p fma.rn.bf16x2 $0, $0, two, z;
                @p fma.rn.bf16x2 $1, $1, two, z;
                @p fma.rn.bf16x2 $2, $2, two, z;
                @p fma.rn.bf16x2 $3, $3, two, z;
                }
                """,
                constraints="=r,=r,=r,=r,r,r",
                args=[packed, sc],
                dtype=(tl.bfloat16, tl.bfloat16),
                is_pure=True,
                pack=4,
            )
            return tl.reshape(tl.join(lo, hi), (R, CB * 2))

        @triton.jit
        def probe_decode(blocks_ptr, scales_ptr, out_ptr, MODE: tl.constexpr):
            r = tl.program_id(0) * 64 + tl.arange(0, 64)
            packed = tl.load(blocks_ptr + r[:, None] * 16 + tl.arange(0, 16)[None, :])
            scale = tl.load(scales_ptr + r[:, None] + tl.arange(0, 1)[None, :])
            if MODE == 2:
                w = decode_cvt(packed, scale)
            elif MODE == 1:
                w = decode_asm(packed, scale)
            else:
                w = decode(packed.to(tl.int32), scale.to(tl.int32), 64, 32)
            tl.store(out_ptr + r[:, None] * 32 + tl.arange(0, 32)[None, :], w)

        @triton.jit
        def grouped(
            x,
            blocks,
            scales,
            out,
            counts,
            E,
            R,
            G,
            K,
            N,
            stride_x,
            stride_out,
            TRANSPOSE: tl.constexpr,
            EXPERTS: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
            DECODE: tl.constexpr,
        ):
            # This program's expert and tile of rows, from the counts: tiles are numbered expert
            # after expert, ceil(count / BLOCK_M) each; a program past the last tile returns.
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            expert_ids = tl.arange(0, EXPERTS)
            rows = tl.load(counts + expert_ids, mask=expert_ids < E, other=0)
            tiles = (rows + BLOCK_M - 1) // BLOCK_M
            tiles_end = tl.cumsum(tiles, 0)
            e = tl.sum((tiles_end <= pid_m).to(tl.int32), 0)
            if e >= E:
                return
            mine = expert_ids == e
            row_end = tl.sum(tl.where(mine, tl.cumsum(rows, 0), 0), 0)
            row_start = row_end - tl.sum(tl.where(mine, rows, 0), 0)
            tile_start = tl.sum(tl.where(mine, tiles_end - tiles, 0), 0)
            offs_m = row_start + (pid_m - tile_start) * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < row_end
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            x_rows = x + offs_m.to(tl.int64)[:, None] * stride_x
            first_row = e.to(tl.int64) * R
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            if TRANSPOSE:
                # out[m, n] = sum_k x[m, k] P[e, n, k]: K = 32 G inputs, N = R outputs; the tile's
                # packed rows are its outputs.
                packed_rows = first_row + offs_n
                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    a = tl.load(
                        x_rows + offs_k[None, :],
                        mask=mask_m[:, None] & (offs_k[None, :] < K),
                        other=0.0,
                    )
                    offs_b = k0 // 2 + tl.arange(0, BLOCK_K // 2)
                    packed = tl.load(
                        blocks + packed_rows[:, None] * (G * 16) + offs_b[None, :],
                        mask=mask_n[:, None] & (offs_b[None, :] < G * 16),
                        other=0,
                    )
                    offs_g = k0 // 32 + tl.arange(0, BLOCK_K // 32)
                    exponent = tl.load(
                        scales + packed_rows[:, None] * G + offs_g[None, :],
                        mask=mask_n[:, None] & (offs_g[None, :] < G),
                        other=127,
                    )
                    if DECODE == 2:
                        weights = decode_cvt(packed, exponent)
                    elif DECODE == 1:
                        weights = decode_asm(packed, exponent)
                    else:
                        weights = decode(
                            packed.to(tl.int32), exponent.to(tl.int32), BLOCK_N, BLOCK_K
                        )
                    acc = tl.dot(a, tl.trans(weights), acc)
            else:
                # out[m, c] = sum_r x[m, r] P[e, r, c]: K = R, N = 32 G; the tile's packed rows are
                # the reduction's.
                offs_b = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
                offs_g = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    a = tl.load(
                        x_rows + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0
                    )
                    packed_rows = first_row + offs_k
                    packed = tl.load(
                        blocks + packed_rows[:, None] * (G * 16) + offs_b[None, :],
                        mask=mask_k[:, None] & (offs_b[None, :] < G * 16),
                        other=0,
                    )
                    exponent = tl.load(
                        scales + packed_rows[:, None] * G + offs_g[None, :],
                        mask=mask_k[:, None] & (offs_g[None, :] < G),
                        other=127,
                    )
                    if DECODE > 0:
                        weights = decode_asm(packed, exponent)
                    else:
                        weights = decode(
                            packed.to(tl.int32), exponent.to(tl.int32), BLOCK_K, BLOCK_N
                        )
                    acc = tl.dot(a, weights, acc)
            out_at = out + offs_m.to(tl.int64)[:, None] * stride_out + offs_n[None, :]
            tl.store(out_at, acc.to(out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

        _KERNEL = grouped
        _PROBE_KERNEL = probe_decode
    return _KERNEL


class PackedExperts(torch.autograd.Function):
    """``x @ P[e]^T`` over a frozen packed stack; the backward gives ``x``'s gradient alone,
    ``dY @ P[e]``, by the same kernel (``mxfp4_gemm.py:675-688``). The stacks are held on the
    context and read again in the backward; ``counts`` is saved."""

    @staticmethod
    def forward(ctx: Any, x: Any, counts: Any, blocks: Any, scales: Any) -> Any:
        ctx.blocks = blocks
        ctx.scales = scales
        ctx.save_for_backward(counts)
        return multiply(x, blocks, scales, counts, transpose=True)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> Any:
        (counts,) = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = multiply(grad.contiguous(), ctx.blocks, ctx.scales, counts, transpose=False)
        return grad_x, None, None, None


def linear(x: Any, blocks: Any, scales: Any, counts: Any) -> Any:
    """``x @ P[e]^T`` for rows sorted by expert: through :class:`PackedExperts` where ``x`` needs a
    gradient, the kernel alone otherwise (``mxfp4_gemm.py:691-694``)."""
    if torch.is_grad_enabled() and x.requires_grad:
        return PackedExperts.apply(x, counts, blocks, scales)
    return multiply(x, blocks, scales, counts, transpose=True)


def _has_gate_activation(module: Any) -> bool:
    """Whether ``module`` exposes a compatible gated activation trait."""
    if not getattr(module, "has_gate", True):
        return False
    return callable(getattr(module, "_apply_gate", None)) or callable(
        getattr(module, "act_fn", None)
    )


def _is_mxfp4_experts(module: Any, *, packed: bool) -> bool:
    """Structural trait discovery for MoE experts modules with ``gate_up_proj`` and ``down_proj``.

    Matches any MoE experts module holding ``num_experts``, both projection stacks, and a
    compatible gated activation trait (``_apply_gate`` or ``act_fn``), without relying on a
    hardcoded model class whitelist.
    """
    from actuator.adapters.loading import is_packed_mxfp4

    num_experts = getattr(module, "num_experts", None)
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts <= 0:
        return False
    if not _has_gate_activation(module):
        return False
    # Read registered parameters without getattr so parametrized stacks are not decoded eagerly.
    gate_up = module._parameters.get("gate_up_proj")
    down = module._parameters.get("down_proj")
    if gate_up is None or down is None:
        return False
    if packed:
        return (
            is_packed_mxfp4(gate_up)
            and is_packed_mxfp4(down)
            and gate_up.dim() == 4
            and down.dim() == 4
            and gate_up.shape[0] == num_experts
            and down.shape[0] == num_experts
            and gate_up.shape[-1] == 16
            and down.shape[-1] == 16
        )
    if getattr(module, _PACKED, None) is not None:
        return False
    if not getattr(module, "is_transposed", True):
        return False
    for param in (gate_up, down):
        if not (
            isinstance(param, torch.nn.Parameter)
            and not is_packed_mxfp4(param)
            and param.ndim == 3
            and param.shape[0] == num_experts
            and param.dtype in (torch.bfloat16, torch.float16)
            and param.device.type == "cuda"
        ):
            return False
    return gate_up.shape[2] == 2 * down.shape[1] and gate_up.shape[1] == down.shape[2]


def install(model: Any) -> dict[str, Any]:
    """Give every compatible MoE experts module of ``model`` whose ``gate_up_proj`` and
    ``down_proj`` are kept packed (``loading.is_packed_mxfp4``) the forward :func:`_forward`, after
    proving the kernel on the first such module's own stacks (:func:`prove`).

    Returns ``active`` (the packed multiply runs), ``modules`` (the experts modules it runs in),
    ``why_not`` (why it does not, where it does not) and ``dense`` (the experts modules given the
    forward that unpacks each stack per call instead, every one of them where the proof failed, so
    a packed load is always computable: transformers' own forward cannot read a packed
    parameter)."""
    found = [
        module for _, module in model.named_modules() if _is_mxfp4_experts(module, packed=True)
    ]
    if not found:
        why = (
            "The model holds no compatible MoE experts module whose expert stacks are kept "
            "in MXFP4."
        )
        return {"active": False, "modules": 0, "why_not": why, "dense": 0}
    first = found[0]
    why = prove({name: _operands(getattr(first, name)) for name in _PROJECTIONS})
    if why is None:
        _grouped_ok(first.gate_up_proj.device)
    for module in found:
        setattr(module, _PACKED, why is None)
        module.forward = types.MethodType(_forward, module)
    if why is None:
        return {"active": True, "modules": len(found), "why_not": None, "dense": 0}
    return {"active": False, "modules": 0, "why_not": why, "dense": len(found)}


def install_dense(model: Any) -> int:
    """Switch PEFT ``ParamWrapper`` adapters around dense bf16/fp16 MoE experts stacks on
    CUDA to separated expert LoRA and Triton grouped GEMMs, avoiding PEFT's full-stack ``baddbmm``
    parametrization fold and ``torch._grouped_mm``'s per-expert host sync off sm_90/sm_100
    (``moe_utils.py:4386-4520``, ``moe_grouped_fp16.py:76-225``). Returns the number of parameter
    wrappers switched."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return 0

    wrappers: list[tuple[Any, Any]] = []
    for _, module in model.named_modules():
        if not isinstance(module, ParamWrapper):
            continue
        if getattr(module, "parameter_name", None) not in _PROJECTIONS:
            continue
        experts = module.get_base_layer()
        if not _is_mxfp4_experts(experts, packed=False):
            continue
        wrappers.append((module, experts))
    if not wrappers:
        return 0
    device = wrappers[0][1]._parameters[_PROJECTIONS[0]].device
    if not _grouped_ok(device):
        return 0
    seen: set[int] = set()
    for wrapper, experts in wrappers:
        if id(experts) not in seen:
            seen.add(id(experts))
            if not getattr(experts, _DENSE, False):
                setattr(experts, _DENSE, True)
                experts.forward = types.MethodType(_forward, experts)
        wrapper.forward = types.MethodType(_dense_wrapper_forward, wrapper)
    return len(wrappers)


def _dense_wrapper_forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
    """Separated-LoRA ``ParamWrapper.forward`` for a dense bf16/fp16 MoE experts stack:
    hands ``(lhs, rhs, scaling)`` on ``experts.<parameter_name>_lora`` to :func:`_forward` instead
    of materializing a dense ``baddbmm`` parametrization over all experts, delegating back to
    PEFT's own ``ParamWrapper.forward`` for multi-adapter, mixed-batch, DoRA, bias or non-CUDA
    calls."""
    from peft.tuners.lora.layer import ParamWrapper

    experts = self.get_base_layer()
    param = getattr(experts, self.parameter_name, None)
    if (
        not getattr(experts, _DENSE, False)
        or param is None
        or param.dtype not in (torch.bfloat16, torch.float16)
        or param.device.type != "cuda"
        or "adapter_names" in kwargs
    ):
        return ParamWrapper.forward(self, x, *args, **kwargs)
    self._check_forward_args(x, *args, **kwargs)
    if self.disable_adapters:
        if self.merged:
            self.unmerge()
        return self.base_layer(x, *args, **kwargs)
    if self.merged:
        return self.base_layer(x, *args, **kwargs)
    active = [a for a in self.active_adapters if a in self.lora_A]
    if not active:
        return self.base_layer(x, *args, **kwargs)
    if len(active) > 1:
        return ParamWrapper.forward(self, x, *args, **kwargs)
    adapter = active[0]
    if getattr(self, "use_dora", {}).get(adapter, False):
        return ParamWrapper.forward(self, x, *args, **kwargs)
    if getattr(self.lora_B[adapter], "bias", None) is not None:
        return ParamWrapper.forward(self, x, *args, **kwargs)
    dropouts = getattr(self, "lora_dropout", None)
    if (
        dropouts is not None
        and adapter in dropouts
        and getattr(dropouts[adapter], "p", 0.0)
        and self.training
    ):
        return ParamWrapper.forward(self, x, *args, **kwargs)
    slot = f"{self.parameter_name}_lora"
    setattr(experts, slot, self.get_delta_factors(adapter))
    try:
        return self.base_layer(x, *args, **kwargs)
    finally:
        setattr(experts, slot, None)


def _operands(param: Any) -> tuple[Any, Any]:
    """A packed stack's ``(blocks, scales)``, its scales moved to its blocks' device first where a
    move left them behind, as the parameter's own ``dequantize`` moves them."""
    if param.scales.device != param.device:
        param.scales = param.scales.to(param.device)
    return param.data, param.scales


def _apply_experts_gate(module: Any, projected: Any) -> Any:
    """Apply ``module``'s gated activation: custom ``_apply_gate`` when present, clamped
    interleaved SwiGLU when ``alpha`` and ``limit`` are present, else ``act_fn(gate) * up``."""
    apply_gate = getattr(module, "_apply_gate", None)
    if callable(apply_gate):
        return apply_gate(projected)
    alpha = getattr(module, "alpha", None)
    limit = getattr(module, "limit", None)
    if alpha is not None and limit is not None:
        gate = projected[..., ::2]
        up = projected[..., 1::2]
        gate = gate.clamp(min=None, max=limit)
        up = up.clamp(min=-limit, max=limit)
        return (up + 1) * (gate * torch.sigmoid(gate * alpha))
    gate, up = projected.chunk(2, dim=-1)
    return module.act_fn(gate) * up


def _forward(
    self: Any,
    hidden_states: Any,
    router_indices: Any = None,
    routing_weights: Any = None,
    *,
    top_k_index: Any = None,
    top_k_weights: Any = None,
) -> Any:
    """An experts module's forward under :func:`install`: transformers'
    ``grouped_mm_experts_forward`` step for step, each projection by :func:`_project`,
    optional biases (``gate_up_proj_bias`` / ``down_proj_bias``), and the module's gated
    activation (:func:`_apply_experts_gate`). ``hidden_states`` is ``(tokens, H)``;
    ``router_indices`` / ``top_k_index`` and ``routing_weights`` / ``top_k_weights`` are
    ``(tokens, k)``."""
    indices = router_indices if router_indices is not None else top_k_index
    r_weights = routing_weights if routing_weights is not None else top_k_weights
    num_top_k = indices.size(-1)
    num_tokens, hidden_dim = hidden_states.shape
    sample_weights = r_weights.reshape(-1)
    expert_ids, perm = torch.sort(indices.reshape(-1))
    x = hidden_states[perm // num_top_k]
    weights = sample_weights[perm]
    on_gpu = expert_ids.device.type == "cuda"
    counts = torch.histc(
        expert_ids.int() if on_gpu else expert_ids.float(),
        bins=self.num_experts,
        min=0,
        max=self.num_experts - 1,
    ).to(torch.int32)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    sentinel_mask = None
    if getattr(self, "_is_expert_parallel", False):
        sentinel_mask = (expert_ids >= self.num_experts).unsqueeze(-1)
        expert_ids = expert_ids.clamp(max=self.num_experts - 1)
        x = x.masked_fill(sentinel_mask, 0.0)

    projected = _project(self, "gate_up_proj", x, counts, offsets)
    gate_up_bias = getattr(self, "gate_up_proj_bias", None)
    if gate_up_bias is not None:
        projected = projected + gate_up_bias[expert_ids]
    if sentinel_mask is not None:
        projected = projected.masked_fill(sentinel_mask, 0.0)
    projected = _apply_experts_gate(self, projected)
    out = _project(self, "down_proj", projected, counts, offsets)
    down_bias = getattr(self, "down_proj_bias", None)
    if down_bias is not None:
        out = out + down_bias[expert_ids]
    if sentinel_mask is not None:
        out = out.masked_fill(sentinel_mask, 0.0)
    if getattr(self, "has_post_expert_norm", False):
        post_norm = getattr(self, "post_expert_norm", None)
        if callable(post_norm):
            out = post_norm(out)

    weighted = out * weights.unsqueeze(-1)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.size(0), device=perm.device)
    weighted = weighted[inverse]
    return weighted.view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)


def _project(self: Any, name: str, x: Any, counts: Any, offsets: Any) -> Any:
    """One projection of rows ``x`` sorted by expert, ``x @ W[e]`` plus the adapter's term where
    ``self.<name>_lora`` holds one: by the packed kernel where :func:`install` proved it; else by
    transformers' own grouped product (``integrations/moe.py:308-336``, which casts ``x`` to the
    weight's dtype) over the stack unpacked for this call, or over the 16-bit weight a merge put in
    the stack's place."""
    from transformers.integrations.moe import _grouped_mm

    from actuator.adapters.loading import is_packed_mxfp4

    weight = getattr(self, name)
    if not is_packed_mxfp4(weight):
        x_in = x.to(weight.dtype)
        if (
            x_in.device.type == "cuda"
            and weight.dtype in (torch.bfloat16, torch.float16)
            and x_in.shape[0] <= 256 * counts.shape[0]
            and _grouped_ok(x_in.device)
        ):
            if torch.is_grad_enabled() and (x_in.requires_grad or weight.requires_grad):
                out = _GroupedLinear.apply(x_in, weight, counts)
            else:
                out = _grouped_gemm(x_in, weight, counts)
        else:
            out = _grouped_mm(x_in, weight, offs=offsets)
    elif getattr(self, _PACKED, False):
        x = x.to(torch.bfloat16)
        out = linear(x, *_operands(weight), counts)
    else:
        out = _grouped_mm(x, weight.dequantize(torch.bfloat16), offs=offsets)
    factors = getattr(self, f"{name}_lora", None)
    if factors is not None:
        out = out + _lora_term(x.to(out.dtype), factors, counts, offsets)
    return out


def _smem_limit(device: Any) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    limit = _SMEM_LIMIT.get(index)
    if limit is None:
        props = torch.cuda.get_device_properties(index)
        limit = getattr(props, "shared_memory_per_block_optin", 0) or 101376
        _SMEM_LIMIT[index] = limit
    return limit


def _fit_smem(
    block_m: int, block_n: int, block_k: int, stages: int, elt: int, limit: int, wgrad: bool
) -> tuple[int, int, int]:
    """Clamp stages and tile size to fit shared memory (``moe_grouped_fp16.py:439-449``)."""
    while (stages - 1) * (
        block_m * (block_n + block_k) if wgrad else block_k * (block_m + block_n)
    ) * elt > limit:
        if stages > 2:
            stages -= 1
        elif not wgrad and block_k > 16:
            block_k //= 2
        elif wgrad and block_m > 16:
            block_m //= 2
        else:
            break
    return block_m, block_k, stages


def _pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


def _grouped_kernels() -> tuple[Any, Any]:
    """Triton bf16/fp16 grouped GEMM and weight-gradient kernels for the adapter term
    (``moe_grouped_fp16.py:76-225``), defined on first use."""
    global _GROUPED_KERNELS
    if _GROUPED_KERNELS is None:
        import triton
        import triton.language as tl

        @triton.jit
        def grouped_gemm(
            a_ptr,
            b_ptr,
            c_ptr,
            counts_ptr,
            E,
            K,
            N,
            stride_am,
            stride_ak,
            stride_be,
            stride_bk,
            stride_bn,
            stride_cm,
            EXPERTS: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            expert_ids = tl.arange(0, EXPERTS)
            rows = tl.load(counts_ptr + expert_ids, mask=expert_ids < E, other=0)
            tiles = (rows + BLOCK_M - 1) // BLOCK_M
            tiles_end = tl.cumsum(tiles, 0)
            e = tl.sum((tiles_end <= pid_m).to(tl.int32), 0)
            if e >= E:
                return
            mine = expert_ids == e
            row_end = tl.sum(tl.where(mine, tl.cumsum(rows, 0), 0), 0)
            row_start = row_end - tl.sum(tl.where(mine, rows, 0), 0)
            tile_start = tl.sum(tl.where(mine, tiles_end - tiles, 0), 0)
            offs_m = row_start + (pid_m - tile_start) * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < row_end
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            offs_m64 = offs_m.to(tl.int64)
            b_base = b_ptr + e.to(tl.int64) * stride_be
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mask_k = offs_k < K
                a = tl.load(
                    a_ptr + offs_m64[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                b = tl.load(
                    b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                )
                acc = tl.dot(a, b, acc)
            out_at = c_ptr + offs_m64[:, None] * stride_cm + offs_n[None, :]
            tl.store(out_at, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

        @triton.jit
        def grouped_wgrad(
            x_ptr,
            g_ptr,
            dw_ptr,
            counts_ptr,
            E,
            K,
            N,
            stride_xm,
            stride_gm,
            stride_de,
            stride_dk,
            stride_dn,
            EXPERTS: tl.constexpr,
            BLOCK_M: tl.constexpr,
            BLOCK_K: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            # dw[e, k, n] = sum_{m in expert e} x[m, k] * g[m, n]; zero for an empty expert.
            e = tl.program_id(0)
            pid_k = tl.program_id(1)
            pid_n = tl.program_id(2)
            expert_ids = tl.arange(0, EXPERTS)
            rows = tl.load(counts_ptr + expert_ids, mask=expert_ids < E, other=0)
            mine = expert_ids == e
            row_end = tl.sum(tl.where(mine, tl.cumsum(rows, 0), 0), 0)
            row_start = row_end - tl.sum(tl.where(mine, rows, 0), 0)
            offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_k = offs_k < K
            mask_n = offs_n < N
            acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
            for m0 in range(row_start, row_end, BLOCK_M):
                offs_m = m0 + tl.arange(0, BLOCK_M)
                mask_m = offs_m < row_end
                offs_m64 = offs_m.to(tl.int64)
                x = tl.load(
                    x_ptr + offs_m64[None, :] * stride_xm + offs_k[:, None],
                    mask=mask_k[:, None] & mask_m[None, :],
                    other=0.0,
                )
                g = tl.load(
                    g_ptr + offs_m64[:, None] * stride_gm + offs_n[None, :],
                    mask=mask_m[:, None] & mask_n[None, :],
                    other=0.0,
                )
                acc = tl.dot(x, g, acc)
            dw_at = (
                dw_ptr
                + e.to(tl.int64) * stride_de
                + offs_k[:, None] * stride_dk
                + offs_n[None, :] * stride_dn
            )
            tl.store(dw_at, acc.to(dw_ptr.dtype.element_ty), mask=mask_k[:, None] & mask_n[None, :])

        _GROUPED_KERNELS = (grouped_gemm, grouped_wgrad)
    return _GROUPED_KERNELS


def _grouped_gemm(a: Any, b: Any, counts: Any) -> Any:
    """``out[m] = a[m] @ b[e(m)]`` for rows sorted by expert (``b`` shape ``(E, K, N)``)."""
    rows, inner = a.shape
    experts, _, cols = b.shape
    out = torch.empty((rows, cols), dtype=a.dtype, device=a.device)
    if rows == 0 or cols == 0:
        return out
    if inner == 0:
        return out.zero_()
    per_expert = rows / max(experts, 1)
    if cols <= 32:
        bn = max(16, _pow2(cols))
        bm, bk, warps, stages = (32, 256, 4, 3) if per_expert <= 128 else (64, 128, 4, 3)
    elif inner <= 32:
        bk = max(16, _pow2(inner))
        bm = 32
        bn = 256
        warps = 4
        stages = 2
    else:
        bm, bn, bk, warps, stages = (
            (32, 128, 64, 4, 3) if per_expert <= 128 else (128, 256, 64, 8, 3)
        )
    bn = max(16, min(bn, _pow2(cols))) if cols > 32 else bn
    bk = max(16, min(bk, _pow2(inner))) if inner > 32 else bk
    bm, bk, stages = _fit_smem(bm, bn, bk, stages, a.element_size(), _smem_limit(a.device), False)
    grid = (-(-rows // bm) + min(experts, rows), -(-cols // bn))
    gemm, _ = _grouped_kernels()
    with torch.cuda.device(a.device):
        gemm[grid](
            a,
            b,
            out,
            counts,
            experts,
            inner,
            cols,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            out.stride(0),
            EXPERTS=_pow2(experts),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )
    return out


def _grouped_wgrad(x: Any, grad: Any, counts: Any) -> Any:
    """``dw[e] = x[e]^T @ grad[e]`` for rows sorted by expert (returns ``(E, K, N)``)."""
    rows, inner = x.shape
    cols = grad.shape[1]
    experts = counts.shape[0]
    dw = torch.empty((experts, inner, cols), dtype=x.dtype, device=x.device)
    if rows == 0:
        return dw.zero_()
    if x.stride(-1) != 1:
        x = x.contiguous()
    if grad.stride(-1) != 1:
        grad = grad.contiguous()
    if cols <= 32:
        bn = max(16, _pow2(cols))
        bm = 32
        bk = 128
        warps = 4
        stages = 3
    elif inner <= 32:
        bk = max(16, _pow2(inner))
        bm = 32
        bn = 128
        warps = 4
        stages = 3
    else:
        bm = 32
        bk = 128
        bn = 128
        warps = 8
        stages = 3
    bk = max(16, min(bk, _pow2(inner))) if inner > 32 else bk
    bn = max(16, min(bn, _pow2(cols))) if cols > 32 else bn
    bm, bk, stages = _fit_smem(bm, bn, bk, stages, x.element_size(), _smem_limit(x.device), True)
    grid = (experts, -(-inner // bk), -(-cols // bn))
    _, wgrad = _grouped_kernels()
    with torch.cuda.device(x.device):
        wgrad[grid](
            x,
            grad,
            dw,
            counts,
            experts,
            inner,
            cols,
            x.stride(0),
            grad.stride(0),
            dw.stride(0),
            dw.stride(1),
            dw.stride(2),
            EXPERTS=_pow2(experts),
            BLOCK_M=bm,
            BLOCK_K=bk,
            BLOCK_N=bn,
            num_warps=warps,
            num_stages=stages,
        )
    return dw


class _GroupedLinear(torch.autograd.Function):
    """Differentiable Triton grouped product ``x @ w[e]`` for dense and adapter expert stacks."""

    @staticmethod
    def forward(ctx: Any, x: Any, weight: Any, counts: Any) -> Any:
        if weight.requires_grad:
            ctx.save_for_backward(x, weight, counts)
            ctx.weight = None
        else:
            ctx.save_for_backward(counts)
            ctx.weight = weight
        return _grouped_gemm(x, weight, counts)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> Any:
        if ctx.weight is None:
            x, weight, counts = ctx.saved_tensors
        else:
            (counts,) = ctx.saved_tensors
            x = None
            weight = ctx.weight
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = _grouped_gemm(grad, weight.transpose(-2, -1), counts)
        if ctx.needs_input_grad[1] and x is not None:
            grad_w = _grouped_wgrad(x, grad, counts)
        return grad_x, grad_w, None


def _grouped_ok(device: Any) -> bool:
    """Whether the Triton grouped adapter kernels run accurately on ``device`` (sm_80+ CUDA),
    checked once per device on both skinny-N and skinny-K shapes (forward, dX and dW)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _GROUPED_OK.get(index)
    if cached is not None:
        return cached
    ok = False
    if torch.cuda.get_device_capability(index) >= (8, 0):
        try:
            dev = torch.device("cuda", index)
            gen = torch.Generator(device=dev).manual_seed(0)
            counts = torch.tensor([0, 7, 19, 0, 33, 5, 0, 11], dtype=torch.int32, device=dev)
            rows = counts.tolist()
            total = sum(rows)
            with torch.autocast("cuda", enabled=False), torch.enable_grad():
                for k, n in ((64, 12), (12, 64)):
                    x0 = torch.randn(total, k, generator=gen, device=dev).to(torch.bfloat16)
                    w0 = torch.randn(8, k, n, generator=gen, device=dev).to(torch.bfloat16)
                    dy = torch.randn(total, n, generator=gen, device=dev).to(torch.bfloat16)
                    x = x0.clone().requires_grad_(True)
                    w = w0.clone().requires_grad_(True)
                    y = _GroupedLinear.apply(x, w, counts)
                    gx, gw = torch.autograd.grad(y, (x, w), dy)
                    xr = x0.float().requires_grad_(True)
                    wr = w0.float().requires_grad_(True)
                    parts = [xe @ wr[e] for e, xe in enumerate(xr.split(rows)) if xe.shape[0]]
                    yr = torch.cat(parts, dim=0)
                    gxr, gwr = torch.autograd.grad(yr, (xr, wr), dy.float())
                    for a, b in ((y, yr), (gx, gxr), (gw, gwr)):
                        scale = b.abs().max().item()
                        if not torch.allclose(
                            a.float(), b, rtol=_TOLERANCE, atol=_TOLERANCE * scale
                        ):
                            raise RuntimeError("mismatch")
            ok = True
        except Exception:  # noqa: BLE001 - fall back to torch._grouped_mm on any failure
            ok = False
    _GROUPED_OK[index] = ok
    return ok


def _lora_term(x: Any, factors: Any, counts: Any, offsets: Any) -> Any:
    """``scaling * (x @ lhs[e]) @ rhs[e]`` for rows sorted by expert, ``factors`` = ``(lhs, rhs,
    scaling)`` (the module's documentation). On sm_80+ CUDA computes both skinny rank-``r`` products
    through Triton grouped kernels with no host transfer (``moe_grouped_fp16.py:76-225``;
    ``moe_utils.py:512-525``); elsewhere falls back to transformers' ``_grouped_mm`` with rank
    padded to a multiple of 8 (``moe_utils.py:3342-3352``)."""
    lhs, rhs, scaling = factors
    if (
        x.device.type == "cuda"
        and x.dtype in (torch.bfloat16, torch.float16)
        and _grouped_ok(x.device)
    ):
        lhs_d = lhs.to(x.dtype)
        rhs_d = rhs.to(x.dtype)
        if torch.is_grad_enabled() and (x.requires_grad or lhs.requires_grad or rhs.requires_grad):
            mid = _GroupedLinear.apply(x, lhs_d, counts)
            return _GroupedLinear.apply(mid, rhs_d, counts) * scaling
        return _grouped_gemm(_grouped_gemm(x, lhs_d, counts), rhs_d, counts) * scaling

    from transformers.integrations.moe import _grouped_mm

    lhs = lhs.to(x.dtype).contiguous()
    rhs = rhs.to(x.dtype).contiguous()
    pad = -lhs.shape[-1] % 8
    if pad:
        lhs = torch.nn.functional.pad(lhs, (0, pad))
        rhs = torch.nn.functional.pad(rhs, (0, 0, 0, pad))
    return _grouped_mm(_grouped_mm(x, lhs, offs=offsets), rhs, offs=offsets) * scaling


def prove(stacks: dict[str, tuple[Any, Any]]) -> str | None:
    """``None`` where the kernel's products equal transformers' decode followed by a float32
    product, within the reference's tolerance, for every stack of ``stacks`` (a name to its
    ``(blocks, scales)``: a layer's own ``gate_up_proj`` and ``down_proj``), both ways, on rows
    routed to three of the experts and to none of the others, some of them spanning several
    tiles; else why not, which stays this process's answer (the module's documentation)."""
    global _REFUSAL
    if _REFUSAL is not None:
        return _REFUSAL
    try:
        with torch.autocast("cuda", enabled=False), torch.no_grad():
            for name, (blocks, scales) in stacks.items():
                problem = _probe(blocks, scales)
                if problem is not None:
                    _REFUSAL = (
                        f"The packed MXFP4 multiply's product with {name} differs from "
                        f"transformers' decode followed by a float32 product ({problem}), so the "
                        "multiply is not used in this process."
                    )
                    break
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is recorded
        lines = str(error).strip().splitlines()
        detail = f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__
        _REFUSAL = (
            f"The packed MXFP4 multiply cannot run here ({detail}), so it is not used in this "
            "process."
        )
    return _REFUSAL


def _probe(blocks: Any, scales: Any) -> str | None:
    """One stack's check for :func:`prove`: the reference's probe (``mxfp4_gemm.py:731-750``) on
    the stack itself, against transformers' own decode (``integrations/mxfp4.py:316-338``) of the
    experts it routes rows to."""
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    experts, outputs, groups, _ = blocks.shape
    chosen = sorted({0, experts // 2, experts - 1})
    rows = [5, 19, 33][: len(chosen)]
    counts = torch.zeros(experts, dtype=torch.int32, device=blocks.device)
    counts[chosen] = torch.tensor(rows, dtype=torch.int32, device=blocks.device)
    generator = torch.Generator(device=blocks.device).manual_seed(0)
    x = torch.randn(sum(rows), groups * 32, generator=generator, device=blocks.device)
    grad = torch.randn(sum(rows), outputs, generator=generator, device=blocks.device)
    x = x.to(torch.bfloat16)
    grad = grad.to(torch.bfloat16)
    got = multiply(x, blocks, scales, counts, transpose=True).float()
    got_t = multiply(grad, blocks, scales, counts, transpose=False).float()
    dense = convert_moe_packed_tensors(blocks[chosen], scales[chosen]).float()  # (n, C, R)
    want = []
    want_t = []
    for i, (x_e, g_e) in enumerate(zip(x.split(rows), grad.split(rows))):
        want.append(x_e.float() @ dense[i])
        want_t.append(g_e.float() @ dense[i].T)
    for label, a, b in (
        ("x @ P^T", got, torch.cat(want)),
        ("dY @ P", got_t, torch.cat(want_t)),
    ):
        scale = b.abs().max().item()
        if not torch.allclose(a, b, rtol=_TOLERANCE, atol=_TOLERANCE * scale):
            difference = (a - b).abs().max().item()
            return f"{label}: largest difference {difference:.4g}, largest value {scale:.4g}"
    return None
