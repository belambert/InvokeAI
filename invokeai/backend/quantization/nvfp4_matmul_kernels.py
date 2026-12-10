"""Triton kernel behind ``nvfp4_matmul``: quantizes an activation to nvfp4 for ``torch._scaled_mm``.

Imported lazily by ``nvfp4_matmul`` on the first call that could use it, because it imports Triton and InvokeAI
imports and runs without it.

One pass over the activation writes both operands cuBLAS needs for the ``A`` side of a block-scaled FP4 GEMM:

* the E2M1 codes, two per byte, upper nibble first. That is ComfyUI's order for nvfp4 weights, and cuBLAS takes the
  weight as stored as long as the activation is packed the same way (a dot product does not care which of a pair it
  reads first, only that both operands agree);
* one ``float8_e4m3fn`` scale per 16-element block, written straight into cuBLAS's tiled block-scale layout (see
  ``block_scale_tiles``), whose rows are padded up to a multiple of 128.

The block scales are relative to a per-tensor global scale (``amax / (6 * 448)``) that the caller computes, so every
block scale fits e4m3's range; the caller multiplies it back into the GEMM's output.
"""

import torch
import triton
import triton.language as tl

from invokeai.backend.quantization.block_scale_tiles import TILE_BLOCKS, TILE_ROWS

# E2M1's largest magnitude and e4m3's: a block scale of amax / 6 relative to a global scale of amax_tensor / (6 * 448)
# never exceeds 448.
E2M1_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16
# The same constant as seen from inside the kernel, which may only read constexpr globals.
_E2M1_MAX: tl.constexpr = tl.constexpr(E2M1_MAX)

# Rows and 16-element blocks one program quantizes. 32 x 8 = 256 rows' worth of 128 elements: big enough to keep loads
# coalesced, small enough that the 3-D register tile does not spill.
_ROWS_PER_PROGRAM = 32
_BLOCKS_PER_PROGRAM = 8


@triton.jit
def _quantize_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    global_scale_ptr,
    rows,
    blocks,
    stride_xm,
    tile_cols,
    ROWS: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    row = pid_m * ROWS + tl.arange(0, ROWS)
    blk = pid_b * BLOCKS + tl.arange(0, BLOCKS)
    elem = tl.arange(0, BLOCK)
    row_ok = row < rows
    blk_ok = blk < blocks

    col = blk[:, None] * BLOCK + elem[None, :]  # [BLOCKS, BLOCK]
    mask = row_ok[:, None, None] & blk_ok[None, :, None]
    x = tl.load(x_ptr + row[:, None, None] * stride_xm + col[None, :, :], mask=mask, other=0.0).to(tl.float32)

    global_scale = tl.load(global_scale_ptr)
    amax = tl.max(tl.abs(x), axis=2)  # [ROWS, BLOCKS]
    # IEEE round-to-nearest division throughout: Triton's default fp32 division is approximate, which can tip a value
    # sitting on a rounding boundary of e4m3 or E2M1 the other way.
    scale = tl.math.div_rn(amax, _E2M1_MAX * global_scale).to(tl.float8e4nv)
    # What cuBLAS will multiply each block by, from the rounded e4m3 scale rather than the exact one, so the codes are
    # quantized against the scale actually applied.
    applied = scale.to(tl.float32) * global_scale
    divisor = tl.where(applied > 0, applied, 1.0)
    q = tl.where(applied[:, :, None] > 0, tl.math.div_rn(x, divisor[:, :, None]), 0.0)

    # Round to the nearest E2M1 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} by counting the midpoints below it.
    a = tl.abs(q)
    code = (
        (a > 0.25).to(tl.uint8)
        + (a > 0.75).to(tl.uint8)
        + (a > 1.25).to(tl.uint8)
        + (a > 1.75).to(tl.uint8)
        + (a > 2.5).to(tl.uint8)
        + (a > 3.5).to(tl.uint8)
        + (a > 5.0).to(tl.uint8)
    )
    code = code | ((q < 0).to(tl.uint8) << 3)

    # Element 2j goes in the upper nibble of byte j.
    pairs = tl.reshape(code, (ROWS, BLOCKS, BLOCK // 2, 2))
    even, odd = tl.split(pairs)
    packed = (even << 4) | odd  # [ROWS, BLOCKS, BLOCK // 2]
    byte_col = blk[:, None] * (BLOCK // 2) + tl.arange(0, BLOCK // 2)[None, :]
    tl.store(
        codes_ptr + row[:, None, None] * (blocks * (BLOCK // 2)) + byte_col[None, :, :],
        packed,
        mask=mask,
    )

    # cuBLAS's tiled layout: tiles of 128 rows x 4 blocks in row-major tile order; inside a tile the entries run over
    # row % 32, then (row % 128) // 32, then block % 4.
    tile = (row[:, None] // 128) * tile_cols + blk[None, :] // 4
    inner = (row[:, None] % 32) * 16 + ((row[:, None] % 128) // 32) * 4 + blk[None, :] % 4
    tl.store(
        scales_ptr + tile * 512 + inner,
        scale.to(tl.uint8, bitcast=True),
        mask=row_ok[:, None] & blk_ok[None, :],
    )


def padded_rows(rows: int) -> int:
    return -(-rows // TILE_ROWS) * TILE_ROWS


def quantize_activation(x: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` (``[rows, K]``, half precision, unit stride in K) as nvfp4 codes ``[rows, K/2]`` and a tiled
    ``float8_e4m3fn`` scale grid of ``padded_rows(rows) * K/16`` entries.

    ``global_scale`` is a float32 scalar tensor on ``x``'s device. The padding rows of the grid are zero, which cuBLAS
    never reads for real rows.
    """
    rows, k = x.shape
    blocks = k // BLOCK
    assert k % BLOCK == 0 and blocks % TILE_BLOCKS == 0, "K must be a multiple of 64"
    codes = torch.empty((rows, k // 2), dtype=torch.uint8, device=x.device)
    scales = torch.zeros(padded_rows(rows) * blocks, dtype=torch.uint8, device=x.device)
    grid = (triton.cdiv(rows, _ROWS_PER_PROGRAM), triton.cdiv(blocks, _BLOCKS_PER_PROGRAM))
    _quantize_kernel[grid](
        x,
        codes,
        scales,
        global_scale,
        rows,
        blocks,
        x.stride(0),
        blocks // TILE_BLOCKS,
        ROWS=_ROWS_PER_PROGRAM,
        BLOCKS=_BLOCKS_PER_PROGRAM,
        BLOCK=BLOCK,
    )
    return codes.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


def nvfp4_rows(
    rows: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """``F.linear(rows, W)`` for an nvfp4 weight as ComfyUI stores it, on the FP4 tensor cores.

    ``weight`` is the packed uint8 ``[N, K/2]``, ``weight_scale`` the tiled block-scale bytes ``[N, K/16]`` and
    ``weight_scale_2`` the float32 global weight scale, all on ``rows``'s device.
    """
    # Per-tensor activation scale, so the largest block scale lands at e4m3's maximum. aminmax reads the activation
    # once without allocating |x|.
    lo, hi = torch.aminmax(rows)
    amax = torch.maximum(hi.abs(), lo.abs()).to(torch.float32)
    global_scale = (amax / (E2M1_MAX * E4M3_MAX)).clamp_min(torch.finfo(torch.float32).tiny)
    codes, scales = quantize_activation(rows, global_scale)
    out_dtype = torch.bfloat16 if rows.dtype == torch.bfloat16 else torch.float32
    out = torch._scaled_mm(
        codes,
        weight.view(torch.float4_e2m1fn_x2).t(),
        scale_a=scales,
        scale_b=weight_scale.view(torch.float8_e4m3fn).flatten(),
        out_dtype=out_dtype,
    )
    # The two global scales cuBLAS did not apply. In fp16 the GEMM's raw sums (up to (6 * 448)^2 per product) would
    # overflow, so that dtype accumulates its output in float32 and is cast after scaling.
    out.mul_((global_scale * weight_scale_2.to(torch.float32)).to(out_dtype))
    if bias is not None:
        out.add_(bias.to(out_dtype))
    return out.to(rows.dtype)
