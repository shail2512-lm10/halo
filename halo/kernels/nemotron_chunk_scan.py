"""Nemotron-H's Mamba-2 chunk scan, with the regions around its cuBLAS contractions fused into
Triton kernels that write the contractions' own layouts, so no operand is permute-copied into bmm
form: the dt chain, the x/D-residual pass, the decayed x, the decay-matrix product M, the inter-chunk
state recurrence, the B/C cast-and-pad and the unpadded output assembly, each an autograd Function
with a fused backward. ``HALO_FUSED_SCAN=0`` keeps the eager path; the CPU path is always eager.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from halo.env import env_flag

logger = logging.getLogger(__name__)

# torch's softplus threshold: beta * x > 20 takes the linear branch, and so does its derivative.
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)

# Fixed tiles, constexpr so one binary serves every sequence length; ``heads`` and ``head_dim`` are
# runtime arguments the tiles mask down to. The kernels read an input's last dim with unit stride,
# which the wrappers' contiguity copies guarantee.
_HB = 64
_BD = 64


def enabled() -> bool:
    """Whether the fused regions replace the eager ones on CUDA; the eager path stays the reference."""
    return env_flag("HALO_FUSED_SCAN", True)


def chunk_pad(length: int, chunk_size: int) -> tuple[int, int]:
    """The chunk layout's padded length and chunk count for a sequence of ``length`` positions."""
    padded = length + (chunk_size - length % chunk_size) % chunk_size
    return padded, padded // chunk_size


@triton.jit(do_not_specialize=["chunks", "groups", "heads_per_group", "chunk"])
def _m_fwd(
    g_ptr,
    cumsum_ptr,
    m_ptr,
    chunks,
    groups,
    heads_per_group,
    chunk,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    BL: tl.constexpr,
    BS: tl.constexpr,
):
    # One program per (batch chunk, group, tile) of the chunk-by-chunk decay matrix: upstream's
    # segment_sum is exp(cumsum[l] - cumsum[s]) on and below the diagonal and zero above it, so the
    # decay matrix never materializes and M is written straight from G and the cumsum.
    pid = tl.program_id(0).to(tl.int64)
    gi = pid % groups
    batch_chunk = pid // groups
    head_base = gi * heads_per_group
    l_tiles = tl.cdiv(chunk, BL)
    tile = tl.program_id(1)
    ll = (tile // l_tiles) * BL + tl.arange(0, BL)
    ss = (tile % l_tiles) * BS + tl.arange(0, BS)
    lm = ll < chunk
    sm = ss < chunk
    tile_mask = lm[:, None] & sm[None, :]
    g_tile = tl.load(g_ptr + ((batch_chunk * groups + gi) * chunk + ll[:, None]) * chunk + ss[None, :], mask=tile_mask, other=0.0)
    batch = batch_chunk // chunks
    chunk_index = batch_chunk % chunks
    cum_chunk_off = batch * stride_cb + chunk_index * stride_cc
    diagonal = ss[None, :] <= ll[:, None]
    for q in tl.range(0, heads_per_group):
        head = head_base + q
        cs_l = tl.load(cumsum_ptr + cum_chunk_off + head * stride_ch + ll * stride_cl, mask=lm, other=0.0)
        cs_s = tl.load(cumsum_ptr + cum_chunk_off + head * stride_ch + ss * stride_cl, mask=sm, other=0.0)
        factor = tl.where(diagonal, tl.exp(cs_l[:, None] - cs_s[None, :]), 0.0)
        tl.store(
            m_ptr + ((batch_chunk * groups * heads_per_group + head) * chunk + ll[:, None]) * chunk + ss[None, :],
            g_tile * factor,
            mask=tile_mask,
        )




# The decay-matrix tiles: [chunk x chunk] per (batch, chunk, group), wide enough to keep the
# head loop's loads coalesced and small enough for one program's registers.
_ML = 32
_MS = 32


@triton.jit(do_not_specialize=["padded_rows", "heads", "head_dim", "chunk", "groups"])
def _x_decay_fwd(
    x_ptr,
    cumsum_ptr,
    out_ptr,
    padded_rows,
    heads,
    head_dim,
    chunk,
    groups,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per (batch, position, head block): the decay is exp(cumsum[chunk's last] - cumsum[position])
    # per head, computed where the eager path materializes it as a small tensor and multiplies in another pass.
    # A pad position's x is zero, so its decayed value is zero without a mask. The store lands in the
    # states contraction's own [batch, chunk, group, head-plane, position] layout, its bmm's first
    # operand as a plain view; a group's heads share the plane's rows.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    chunks = padded_rows // chunk
    chunk_index = position // chunk
    # The cumsum's last axis is the position within the chunk, not the absolute one.
    in_chunk = position % chunk
    cum_batch = batch * stride_cb + chunk_index * stride_cc
    heads_per_group = heads // groups
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    gg = hh // heads_per_group
    qq = hh % heads_per_group
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    mask2d = hm[:, None] & dm[None, :]
    cs_pos = tl.load(cumsum_ptr + cum_batch + hh * stride_ch + in_chunk * stride_cl, mask=hm, other=0.0)
    cs_last = tl.load(cumsum_ptr + cum_batch + hh * stride_ch + (chunk - 1) * stride_cl, mask=hm, other=0.0)
    decay = tl.exp(cs_last - cs_pos)
    x_tile = tl.load(
        x_ptr
        + ((batch * chunks + chunk_index) * heads + hh[:, None]) * (chunk * head_dim)
        + in_chunk * head_dim
        + dd[None, :],
        mask=mask2d,
        other=0.0,
    )
    tl.store(
        out_ptr
        + (((batch * chunks + chunk_index) * groups + gg[:, None]) * heads_per_group * head_dim
           + qq[:, None] * head_dim
           + dd[None, :])
        * chunk
        + in_chunk,
        x_tile * decay[:, None],
        mask=mask2d,
    )


@triton.jit(do_not_specialize=["padded_rows", "heads", "head_dim", "chunk", "groups"])
def _x_decay_bwd(
    grad_out_ptr,
    x_ptr,
    cumsum_ptr,
    grad_x_ptr,
    grad_cs_rows_ptr,
    padded_rows,
    heads,
    head_dim,
    chunk,
    groups,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # x's gradient carries the decayed gradient back, and the cumsum's accumulates the per-head sum
    # of the gradient against x, which the caller splits between each position and its chunk's last.
    # The gradient arrives in the states contraction's own layout, the store returns to the
    # head-major chunk layout the diagonal's contraction reads.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    chunks = padded_rows // chunk
    chunk_index = position // chunk
    # The cumsum's last axis is the position within the chunk, not the absolute one.
    in_chunk = position % chunk
    cum_batch = batch * stride_cb + chunk_index * stride_cc
    heads_per_group = heads // groups
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    gg = hh // heads_per_group
    qq = hh % heads_per_group
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    mask2d = hm[:, None] & dm[None, :]
    cs_pos = tl.load(cumsum_ptr + cum_batch + hh * stride_ch + in_chunk * stride_cl, mask=hm, other=0.0)
    cs_last = tl.load(cumsum_ptr + cum_batch + hh * stride_ch + (chunk - 1) * stride_cl, mask=hm, other=0.0)
    decay = tl.exp(cs_last - cs_pos)
    grad_tile = tl.load(
        grad_out_ptr
        + (((batch * chunks + chunk_index) * groups + gg[:, None]) * heads_per_group * head_dim
           + qq[:, None] * head_dim
           + dd[None, :])
        * chunk
        + in_chunk,
        mask=mask2d,
        other=0.0,
    )
    x_tile = tl.load(
        x_ptr
        + ((batch * chunks + chunk_index) * heads + hh[:, None]) * (chunk * head_dim)
        + in_chunk * head_dim
        + dd[None, :],
        mask=mask2d,
        other=0.0,
    )
    tl.store(
        grad_x_ptr
        + ((batch * chunks + chunk_index) * heads + hh[:, None]) * (chunk * head_dim)
        + in_chunk * head_dim
        + dd[None, :],
        grad_tile * decay[:, None],
        mask=mask2d,
    )
    tl.store(grad_cs_rows_ptr + row * heads + hh, tl.sum(grad_tile * x_tile * decay[:, None], axis=1), mask=hm)


class _XDecay(torch.autograd.Function):
    """``x_decay``'s forward and backward; the module docstring says what it replaces."""

    @staticmethod
    def forward(ctx, x, a_cumsum, chunk, groups):
        batch, chunks, heads, _, head_dim = x.shape
        padded_rows = chunks * chunk
        heads_per_group = heads // groups
        out = torch.empty(
            (batch, chunks, groups, heads_per_group * head_dim, chunk), dtype=torch.float32, device=x.device
        )
        grid = (batch * padded_rows, triton.cdiv(heads, _HB))
        _x_decay_fwd[grid](
            x,
            a_cumsum,
            out,
            padded_rows,
            heads,
            head_dim,
            chunk,
            groups,
            a_cumsum.stride(0),
            a_cumsum.stride(1),
            a_cumsum.stride(2),
            a_cumsum.stride(3),
            BD=_BD,
            HB=_HB,
        )
        ctx.save_for_backward(x, a_cumsum)
        ctx.chunk = chunk
        ctx.groups = groups
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, a_cumsum = ctx.saved_tensors
        chunk, groups = ctx.chunk, ctx.groups
        batch, chunks, heads, _, head_dim = x.shape
        padded_rows = chunks * chunk
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        grad_cs_rows = torch.empty((batch * padded_rows, heads), dtype=torch.float32, device=x.device)
        grid = (batch * padded_rows, triton.cdiv(heads, _HB))
        _x_decay_bwd[grid](
            grad_out,
            x,
            a_cumsum,
            grad_x,
            grad_cs_rows,
            padded_rows,
            heads,
            head_dim,
            chunk,
            groups,
            a_cumsum.stride(0),
            a_cumsum.stride(1),
            a_cumsum.stride(2),
            a_cumsum.stride(3),
            BD=_BD,
            HB=_HB,
        )
        # decay is exp(cumsum's last - cumsum at the position): each position's cumsum takes the
        # gradient negated, and its chunk's last takes the same sum over every position added.
        per_chunk = grad_cs_rows.view(batch, chunks, chunk, heads).sum(2)
        grad_cs = -grad_cs_rows.view(batch, chunks, chunk, heads).permute(0, 3, 1, 2)
        grad_cs[:, :, :, -1] += per_chunk.permute(0, 2, 1)
        return grad_x, grad_cs, None, None


def x_decay(x, a_cumsum, chunk_size, groups):
    """``x`` decayed by exp(cumsum's last - cumsum at the position), in the states contraction's own
    [batch, chunk, group, head-plane, position] layout, its bmm's first operand as a plain view."""
    if not x.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    x = x if x.is_contiguous() else x.contiguous()
    a_cumsum = a_cumsum if a_cumsum.is_contiguous() else a_cumsum.contiguous()
    return _XDecay.apply(x, a_cumsum, chunk_size, groups)


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim", "chunk", "groups"])
def _output_fwd(
    y_diag_ptr,
    y_off_ptr,
    residual_ptr,
    cumsum_ptr,
    out_ptr,
    valid_rows,
    padded_rows,
    heads,
    head_dim,
    chunk,
    groups,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per unpadded (batch, position, head block): the diagonal and the states' offset
    # contribution, the offset's exp(cumsum) factor and the residual, one store where the eager path
    # runs an exp, a product, two adds and the unpadded slice. The diagonal arrives in the head-major
    # chunk layout its bmm wrote, the offset contribution in the states contraction's group-major
    # one, its head's plane read per group.
    row = tl.program_id(0).to(tl.int64)
    position = row % valid_rows
    chunks = padded_rows // chunk
    # The cumsum's last axis is the position within the chunk, not the absolute one.
    cum_batch = row // valid_rows * stride_cb + position // chunk * stride_cc
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    heads_per_group = heads // groups
    gg = hh // heads_per_group
    qq = hh % heads_per_group
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    mask2d = hm[:, None] & dm[None, :]
    cs = tl.load(cumsum_ptr + cum_batch + hh * stride_ch + position % chunk * stride_cl, mask=hm, other=0.0)
    y_diag = tl.load(
        y_diag_ptr
        + ((row // valid_rows * chunks + position // chunk) * heads + hh[:, None]) * (chunk * head_dim)
        + position % chunk * head_dim
        + dd[None, :],
        mask=mask2d,
        other=0.0,
    )
    y_off = tl.load(
        y_off_ptr
        + ((row // valid_rows * chunks + position // chunk) * groups + gg[:, None]) * (chunk * heads_per_group * head_dim)
        + position % chunk * heads_per_group * head_dim
        + qq[:, None] * head_dim
        + dd[None, :],
        mask=mask2d,
        other=0.0,
    )
    residual = tl.load(residual_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :], mask=mask2d, other=0.0)
    tl.store(
        out_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
        y_diag + y_off * tl.exp(cs)[:, None] + residual,
        mask=mask2d,
    )


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim", "chunk", "groups"])
def _output_bwd(
    grad_out_ptr,
    y_off_ptr,
    cumsum_ptr,
    grad_y_diag_ptr,
    grad_y_off_ptr,
    grad_residual_ptr,
    grad_cs_rows_ptr,
    valid_rows,
    padded_rows,
    heads,
    head_dim,
    chunk,
    groups,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per padded (batch, position, head block): the unpadded gradient flows to the
    # diagonal and the residual unchanged, to the offset contribution through exp(cumsum), and to
    # the cumsum as the per-head sum against the offset contribution; a pad position takes zeros,
    # the slice's own backward. The gradients return in the layouts their bmms read.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    chunks = padded_rows // chunk
    valid = position < valid_rows
    # The cumsum's last axis is the position within the chunk, not the absolute one.
    cum_batch = batch * stride_cb + position // chunk * stride_cc
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    heads_per_group = heads // groups
    gg = hh // heads_per_group
    qq = hh % heads_per_group
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    mask2d = hm[:, None] & dm[None, :]
    grad = tl.load(
        grad_out_ptr + (batch * valid_rows + position) * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
        mask=mask2d & valid,
        other=0.0,
    )
    cs = tl.load(cumsum_ptr + cum_batch + hh * stride_ch + position % chunk * stride_cl, mask=hm, other=0.0)
    factor = tl.exp(cs)
    y_off = tl.load(
        y_off_ptr
        + ((batch * chunks + position // chunk) * groups + gg[:, None]) * (chunk * heads_per_group * head_dim)
        + position % chunk * heads_per_group * head_dim
        + qq[:, None] * head_dim
        + dd[None, :],
        mask=mask2d,
        other=0.0,
    )
    tl.store(
        grad_y_diag_ptr
        + ((batch * chunks + position // chunk) * heads + hh[:, None]) * (chunk * head_dim)
        + position % chunk * head_dim
        + dd[None, :],
        grad,
        mask=mask2d,
    )
    tl.store(
        grad_y_off_ptr
        + ((batch * chunks + position // chunk) * groups + gg[:, None]) * (chunk * heads_per_group * head_dim)
        + position % chunk * heads_per_group * head_dim
        + qq[:, None] * head_dim
        + dd[None, :],
        grad * factor[:, None],
        mask=mask2d,
    )
    tl.store(grad_residual_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :], grad, mask=mask2d)
    tl.store(grad_cs_rows_ptr + row * heads + hh, tl.sum(grad * y_off * factor[:, None], axis=1), mask=hm)


class _OutputAssembly(torch.autograd.Function):
    """``output_assembly``'s forward and backward; the module docstring says what it replaces."""

    @staticmethod
    def forward(ctx, y_diag, y_off_raw, residual, a_cumsum, valid_rows, chunk, groups):
        batch, chunks, heads, _, head_dim = y_diag.shape
        padded_rows = chunks * chunk
        out = torch.empty((batch, valid_rows, heads, head_dim), dtype=torch.float32, device=y_diag.device)
        grid = (batch * valid_rows, triton.cdiv(heads, _HB))
        _output_fwd[grid](
            y_diag,
            y_off_raw,
            residual,
            a_cumsum,
            out,
            valid_rows,
            padded_rows,
            heads,
            head_dim,
            chunk,
            groups,
            a_cumsum.stride(0),
            a_cumsum.stride(1),
            a_cumsum.stride(2),
            a_cumsum.stride(3),
            BD=_BD,
            HB=_HB,
        )
        ctx.save_for_backward(y_off_raw, a_cumsum)
        ctx.assembly_dims = (valid_rows, padded_rows, heads, head_dim, chunk, groups, batch, chunks)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        y_off_raw, a_cumsum = ctx.saved_tensors
        valid_rows, padded_rows, heads, head_dim, chunk, groups, batch, chunks = ctx.assembly_dims
        grad_out = grad_out.contiguous()
        # The gradients return in the layouts their contractions read: the diagonal head-major
        # chunked, the offset contribution group-major as the states contraction wrote it.
        grad_y_diag = torch.empty((batch, chunks, heads, chunk, head_dim), dtype=torch.float32, device=y_off_raw.device)
        grad_y_off = torch.empty(
            (batch, chunks, groups, (heads // groups) * head_dim, chunk), dtype=torch.float32, device=y_off_raw.device
        )
        grad_residual = torch.empty((batch, padded_rows, heads, head_dim), dtype=torch.float32, device=y_off_raw.device)
        grad_cs_rows = torch.empty((batch * padded_rows, heads), dtype=torch.float32, device=y_off_raw.device)
        grid = (batch * padded_rows, triton.cdiv(heads, _HB))
        _output_bwd[grid](
            grad_out,
            y_off_raw,
            a_cumsum,
            grad_y_diag,
            grad_y_off,
            grad_residual,
            grad_cs_rows,
            valid_rows,
            padded_rows,
            heads,
            head_dim,
            chunk,
            groups,
            a_cumsum.stride(0),
            a_cumsum.stride(1),
            a_cumsum.stride(2),
            a_cumsum.stride(3),
            BD=_BD,
            HB=_HB,
        )
        grad_cs = grad_cs_rows.view(batch, padded_rows // chunk, chunk, heads).permute(0, 3, 1, 2)
        return grad_y_diag, grad_y_off, grad_residual, grad_cs, None, None, None


def output_assembly(y_diag, y_off_raw, residual, a_cumsum, valid_rows, chunk_size, groups):
    """The scan's output, unpadded: the diagonal, the offset contribution times its decay, and the
    residual. The kernels read the contractions' own layouts, so no operand is first copied flat."""
    if not y_diag.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    y_diag = y_diag if y_diag.is_contiguous() else y_diag.contiguous()
    y_off_raw = y_off_raw if y_off_raw.is_contiguous() else y_off_raw.contiguous()
    residual = residual if residual.is_contiguous() else residual.contiguous()
    a_cumsum = a_cumsum if a_cumsum.is_contiguous() else a_cumsum.contiguous()
    return _OutputAssembly.apply(y_diag, y_off_raw, residual, a_cumsum, valid_rows, chunk_size, groups)


@triton.jit(do_not_specialize=["chunks", "groups", "heads_per_group", "chunk"])
def _m_bwd_g(
    grad_m_ptr,
    cumsum_ptr,
    grad_g_ptr,
    chunks,
    groups,
    heads_per_group,
    chunk,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    BL: tl.constexpr,
    BS: tl.constexpr,
):
    # G's gradient sums the heads of its group against the decay factor, which the cumsum
    # recomputes: the same traversal as the forward, one pass over the gradient.
    pid = tl.program_id(0).to(tl.int64)
    gi = pid % groups
    batch_chunk = pid // groups
    head_base = gi * heads_per_group
    l_tiles = tl.cdiv(chunk, BL)
    tile = tl.program_id(1)
    ll = (tile // l_tiles) * BL + tl.arange(0, BL)
    ss = (tile % l_tiles) * BS + tl.arange(0, BS)
    lm = ll < chunk
    sm = ss < chunk
    tile_mask = lm[:, None] & sm[None, :]
    batch = batch_chunk // chunks
    chunk_index = batch_chunk % chunks
    cum_chunk_off = batch * stride_cb + chunk_index * stride_cc
    diagonal = ss[None, :] <= ll[:, None]
    grad_tile = tl.zeros((BL, BS), dtype=tl.float32)
    for q in tl.range(0, heads_per_group):
        head = head_base + q
        cs_l = tl.load(cumsum_ptr + cum_chunk_off + head * stride_ch + ll * stride_cl, mask=lm, other=0.0)
        cs_s = tl.load(cumsum_ptr + cum_chunk_off + head * stride_ch + ss * stride_cl, mask=sm, other=0.0)
        factor = tl.where(diagonal, tl.exp(cs_l[:, None] - cs_s[None, :]), 0.0)
        grad_m_tile = tl.load(
            grad_m_ptr
            + ((batch_chunk * groups * heads_per_group + head) * chunk + ll[:, None]) * chunk + ss[None, :],
            mask=tile_mask,
            other=0.0,
        )
        grad_tile += grad_m_tile * factor
    tl.store(
        grad_g_ptr + ((batch_chunk * groups + gi) * chunk + ll[:, None]) * chunk + ss[None, :],
        grad_tile,
        mask=tile_mask,
    )


@triton.jit(do_not_specialize=["chunks", "groups", "heads_per_group", "chunk"])
def _m_bwd_cs(
    grad_m_ptr,
    g_ptr,
    cumsum_ptr,
    out_ptr,
    chunks,
    groups,
    heads_per_group,
    chunk,
    stride_cb,
    stride_ch,
    stride_cc,
    stride_cl,
    ROW: tl.constexpr,
    BL: tl.constexpr,
    BS: tl.constexpr,
):
    # The cumsum's gradient per (batch, head, chunk) position: each M[l, s] adds its X = grad * G *
    # factor to row l and subtracts it from column s, as segment_sum[l, s] is cumsum[l] - cumsum[s].
    # ROW sums X over s for every l; the column pass sums over l for every s. One program per
    # (batch, chunk, head), both halves into a [rows, chunk] buffer the caller subtracts.
    pid = tl.program_id(0).to(tl.int64)
    head = pid % (groups * heads_per_group)
    batch_chunk = pid // (groups * heads_per_group)
    gi = head // heads_per_group
    q = head % heads_per_group
    batch = batch_chunk // chunks
    chunk_index = batch_chunk % chunks
    cum_chunk_off = batch * stride_cb + chunk_index * stride_cc + head * stride_ch
    if ROW:
        for l0 in tl.range(0, chunk, BL):
            ll = l0 + tl.arange(0, BL)
            lm = ll < chunk
            cs_l = tl.load(cumsum_ptr + cum_chunk_off + ll * stride_cl, mask=lm, other=0.0)
            row_sum = tl.zeros((BL,), dtype=tl.float32)
            for s0 in tl.range(0, chunk, BS):
                ss = s0 + tl.arange(0, BS)
                sm = ss < chunk
                tile_mask = lm[:, None] & sm[None, :]
                cs_s = tl.load(cumsum_ptr + cum_chunk_off + ss * stride_cl, mask=sm, other=0.0)
                factor = tl.where(ss[None, :] <= ll[:, None], tl.exp(cs_l[:, None] - cs_s[None, :]), 0.0)
                grad_m_tile = tl.load(
                    grad_m_ptr
                    + ((batch_chunk * groups * heads_per_group + head) * chunk + ll[:, None]) * chunk + ss[None, :],
                    mask=tile_mask,
                    other=0.0,
                )
                g_tile = tl.load(
                    g_ptr + ((batch_chunk * groups + gi) * chunk + ll[:, None]) * chunk + ss[None, :],
                    mask=tile_mask,
                    other=0.0,
                )
                row_sum += tl.sum(grad_m_tile * g_tile * factor, axis=1)
            tl.store(out_ptr + pid * chunk + ll, row_sum, mask=lm)
    else:
        for s0 in tl.range(0, chunk, BS):
            ss = s0 + tl.arange(0, BS)
            sm = ss < chunk
            cs_s = tl.load(cumsum_ptr + cum_chunk_off + ss * stride_cl, mask=sm, other=0.0)
            col_sum = tl.zeros((BS,), dtype=tl.float32)
            for l0 in tl.range(0, chunk, BL):
                ll = l0 + tl.arange(0, BL)
                lm = ll < chunk
                tile_mask = lm[:, None] & sm[None, :]
                cs_l = tl.load(cumsum_ptr + cum_chunk_off + ll * stride_cl, mask=lm, other=0.0)
                factor = tl.where(ss[None, :] <= ll[:, None], tl.exp(cs_l[:, None] - cs_s[None, :]), 0.0)
                grad_m_tile = tl.load(
                    grad_m_ptr
                    + ((batch_chunk * groups * heads_per_group + head) * chunk + ll[:, None]) * chunk + ss[None, :],
                    mask=tile_mask,
                    other=0.0,
                )
                g_tile = tl.load(
                    g_ptr + ((batch_chunk * groups + gi) * chunk + ll[:, None]) * chunk + ss[None, :],
                    mask=tile_mask,
                    other=0.0,
                )
                col_sum += tl.sum(grad_m_tile * g_tile * factor, axis=0)
            tl.store(out_ptr + pid * chunk + ss, col_sum, mask=sm)


class _MProducer(torch.autograd.Function):
    """``m_producer``'s forward and backward; the module docstring says what it replaces."""

    @staticmethod
    def forward(ctx, g, a_cumsum, groups, heads_per_group, chunk):
        batch, chunks = g.shape[:2]
        m = torch.empty((batch, chunks, groups * heads_per_group, chunk, chunk), dtype=torch.float32, device=g.device)
        grid = (batch * chunks * groups, triton.cdiv(chunk, _ML) * triton.cdiv(chunk, _MS))
        _m_fwd[grid](
            g,
            a_cumsum,
            m,
            chunks,
            groups,
            heads_per_group,
            chunk,
            a_cumsum.stride(0),
            a_cumsum.stride(1),
            a_cumsum.stride(2),
            a_cumsum.stride(3),
            BL=_ML,
            BS=_MS,
        )
        ctx.save_for_backward(g, a_cumsum)
        ctx.scan_dims = (chunks, groups, heads_per_group, chunk)
        return m

    @staticmethod
    def backward(ctx, grad_m):
        g, a_cumsum = ctx.saved_tensors
        chunks, groups, heads_per_group, chunk = ctx.scan_dims
        batch = g.shape[0]
        grad_m = grad_m.contiguous()
        tiles = triton.cdiv(chunk, _ML) * triton.cdiv(chunk, _MS)
        strides = (a_cumsum.stride(0), a_cumsum.stride(1), a_cumsum.stride(2), a_cumsum.stride(3))
        grad_g = None
        if ctx.needs_input_grad[0]:
            grad_g = torch.empty_like(g)
            _m_bwd_g[(batch * chunks * groups, tiles)](
                grad_m,
                a_cumsum,
                grad_g,
                chunks,
                groups,
                heads_per_group,
                chunk,
                *strides,
                BL=_ML,
                BS=_MS,
            )
        grad_a_cumsum = None
        if ctx.needs_input_grad[1]:
            heads = groups * heads_per_group
            row = torch.empty((batch * chunks * heads, chunk), dtype=torch.float32, device=g.device)
            column = torch.empty((batch * chunks * heads, chunk), dtype=torch.float32, device=g.device)
            for out, row_pass in ((row, True), (column, False)):
                _m_bwd_cs[(batch * chunks * heads,)](
                    grad_m,
                    g,
                    a_cumsum,
                    out,
                    chunks,
                    groups,
                    heads_per_group,
                    chunk,
                    *strides,
                    ROW=row_pass,
                    BL=_ML,
                    BS=_MS,
                )
            grad_a_cumsum = (row - column).view(batch, chunks, heads, chunk).permute(0, 2, 1, 3)
        return grad_g, grad_a_cumsum, None, None, None


def m_producer(g, a_cumsum, groups, heads_per_group, chunk_size):
    """M = G * exp(segment_sum(A)) without materializing the decay matrix, from the cumsum alone.

    Upstream materializes the chunk-by-chunk decay matrix L, multiplies it into M and keeps both
    for the backward — two [batch, chunk, l, s, heads] tensors the scan reads and writes a pass at
    a time; the kernel writes M on and below the diagonal straight from the cumsum and G.
    """
    if not g.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    g = g if g.is_contiguous() else g.contiguous()
    a_cumsum = a_cumsum if a_cumsum.is_contiguous() else a_cumsum.contiguous()
    return _MProducer.apply(g, a_cumsum, groups, heads_per_group, chunk_size)


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads"])
def _dt_chain_fwd(
    dt_ptr,
    bias_ptr,
    a_ptr,
    dt_out_ptr,
    a_dt_out_ptr,
    valid_rows,
    padded_rows,
    heads,
    dt_min,
    dt_max,
    SOFTPLUS: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per (batch, position) row of the padded chunk layout; a pad row writes zeros to
    # ``a_dt`` and nothing to ``dt``, which has no padded positions.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    valid = position < valid_rows
    for h0 in tl.range(0, heads, HB):
        hh = h0 + tl.arange(0, HB)
        hm = hh < heads
        dt = tl.load(dt_ptr + (batch * valid_rows + position) * heads + hh, mask=hm & valid, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + hh, mask=hm, other=0.0).to(tl.float32)
        t = dt + bias
        s = tl.where(t > _SOFTPLUS_THRESHOLD, t, tl.log(1.0 + tl.exp(t))) if SOFTPLUS else t
        clamped = tl.minimum(tl.maximum(s, dt_min), dt_max)
        a = tl.load(a_ptr + hh, mask=hm, other=0.0).to(tl.float32)
        if valid:
            tl.store(dt_out_ptr + (batch * valid_rows + position) * heads + hh, clamped, mask=hm)
        tl.store(a_dt_out_ptr + row * heads + hh, tl.where(valid, a * clamped, 0.0), mask=hm)


@triton.jit(do_not_specialize=["valid_rows", "heads"])
def _dt_chain_bwd(
    dt_ptr,
    bias_ptr,
    grad_out_ptr,
    grad_dt_ptr,
    valid_rows,
    heads,
    dt_min,
    dt_max,
    SOFTPLUS: tl.constexpr,
    HB: tl.constexpr,
):
    # The clamped softplus's gradient: the clamp's bounds pass through (torch's own backward), the
    # linear branch of the threshold takes 1. Stored in float32; the sums over batch and position,
    # for ``dt_bias`` and the broadcast ``A``, are deterministic torch reductions on the result.
    row = tl.program_id(0).to(tl.int64)
    for h0 in tl.range(0, heads, HB):
        hh = h0 + tl.arange(0, HB)
        hm = hh < heads
        dt = tl.load(dt_ptr + row * heads + hh, mask=hm, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + hh, mask=hm, other=0.0).to(tl.float32)
        grad = tl.load(grad_out_ptr + row * heads + hh, mask=hm, other=0.0).to(tl.float32)
        t = dt + bias
        if SOFTPLUS:
            s = tl.where(t > _SOFTPLUS_THRESHOLD, t, tl.log(1.0 + tl.exp(t)))
            slope = tl.where(t > _SOFTPLUS_THRESHOLD, 1.0, tl.sigmoid(t))
        else:
            s = t
            slope = 1.0
        in_bounds = (s >= dt_min) & (s <= dt_max)
        tl.store(grad_dt_ptr + row * heads + hh, grad * slope * in_bounds, mask=hm)


class _DtChain(torch.autograd.Function):
    """``dt_chain``'s forward and backward; the module docstring says what the kernels replace."""

    @staticmethod
    def forward(ctx, dt, dt_bias, a, dt_softplus, dt_min, dt_max, chunk_size):
        batch, valid_rows, heads = dt.shape
        padded_rows, _ = chunk_pad(valid_rows, chunk_size)
        dt_proc = torch.empty((batch, valid_rows, heads), dtype=torch.float32, device=dt.device)
        a_dt = torch.empty((batch, padded_rows, heads), dtype=torch.float32, device=dt.device)
        _dt_chain_fwd[(batch * padded_rows,)](
            dt,
            dt_bias,
            a,
            dt_proc,
            a_dt,
            valid_rows,
            padded_rows,
            heads,
            dt_min,
            dt_max,
            SOFTPLUS=dt_softplus,
            HB=_HB,
        )
        ctx.save_for_backward(dt, dt_bias, a, dt_proc)
        ctx.dt_softplus = dt_softplus
        ctx.dt_min = dt_min
        ctx.dt_max = dt_max
        return dt_proc, a_dt

    @staticmethod
    def backward(ctx, grad_dt_proc, grad_a_dt):
        dt, dt_bias, a, dt_proc = ctx.saved_tensors
        batch, valid_rows, heads = dt.shape
        grad_dt = grad_bias = grad_a = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            # dt's processed form feeds both the hidden states' product and A's, so the gradient
            # that reaches the clamped softplus carries both: the caller's and A's contribution.
            grad_out = grad_dt_proc.contiguous()
            if grad_a_dt is not None:
                # a_dt is padded into the chunk layout; its pad rows carry no gradient to dt.
                grad_out = grad_out + grad_a_dt[:, :valid_rows].contiguous() * a
            grad_t = torch.empty((batch, valid_rows, heads), dtype=torch.float32, device=dt.device)
            _dt_chain_bwd[(batch * valid_rows,)](
                dt,
                dt_bias,
                grad_out,
                grad_t,
                valid_rows,
                heads,
                ctx.dt_min,
                ctx.dt_max,
                SOFTPLUS=ctx.dt_softplus,
                HB=_HB,
            )
            if ctx.needs_input_grad[0]:
                grad_dt = grad_t.to(dt.dtype)
            if ctx.needs_input_grad[1]:
                grad_bias = grad_t.sum((0, 1)).to(dt_bias.dtype)
        if grad_a_dt is not None and ctx.needs_input_grad[2]:
            grad_a = (grad_a_dt[:, :valid_rows].contiguous() * dt_proc).sum((0, 1)).to(a.dtype)
        return grad_dt, grad_bias, grad_a, None, None, None, None


def dt_chain(dt, dt_bias, a, dt_softplus, dt_limit, chunk_size):
    """Processed ``dt`` and ``A * dt`` padded into chunk layout, in one pass over both.

    The plain path runs the clamped-softplus chain in the activation's dtype; the kernel computes
    it in float32, the accuracy the ``.float()`` at its end already intends.
    """
    if not dt.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    dt = dt if dt.is_contiguous() else dt.contiguous()
    dt_bias = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    a = a if a.is_contiguous() else a.contiguous()
    return _DtChain.apply(dt, dt_bias, a, bool(dt_softplus), float(dt_limit[0]), float(dt_limit[1]), chunk_size)


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim", "chunk"])
def _x_residual_fwd(
    hidden_ptr,
    dt_ptr,
    d_ptr,
    x_ptr,
    residual_ptr,
    valid_rows,
    padded_rows,
    heads,
    head_dim,
    chunk,
    stride_hb,
    stride_hl,
    stride_hh,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per (batch, position, head block). The pad positions load nothing and write zeros,
    # so the chunk layout the contractions read needs no eager pad. ``x`` lands in the head-major
    # chunk layout the diagonal contraction's bmm reads as a plain view.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    chunks = padded_rows // chunk
    valid = position < valid_rows
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    load_mask = hm[:, None] & dm[None, :] & valid
    hidden = tl.load(
        hidden_ptr + (batch * stride_hb + position * stride_hl) + hh[:, None] * stride_hh + dd[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    dt = tl.load(dt_ptr + (batch * valid_rows + position) * heads + hh, mask=hm & valid, other=0.0)
    d = tl.load(d_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    store_mask = hm[:, None] & dm[None, :]
    tl.store(
        x_ptr
        + ((batch * chunks + position // chunk) * heads + hh[:, None]) * (chunk * head_dim)
        + position % chunk * head_dim
        + dd[None, :],
        hidden * dt[:, None],
        mask=store_mask,
    )
    tl.store(
        residual_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
        d[:, None] * hidden,
        mask=store_mask,
    )


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim", "chunk"])
def _x_residual_bwd(
    grad_x_ptr,
    grad_residual_ptr,
    dt_ptr,
    d_ptr,
    grad_hidden_ptr,
    valid_rows,
    padded_rows,
    heads,
    head_dim,
    chunk,
    stride_hb,
    stride_hl,
    stride_hh,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # ``hidden``'s gradient carries both products' gradients back through their factors, one pass
    # over the padded layout whose store keeps to the valid positions. ``grad_x`` arrives in the
    # head-major chunk layout the forward wrote.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    chunks = padded_rows // chunk
    valid = position < valid_rows
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    load_mask = hm[:, None] & dm[None, :]
    grad_x = tl.load(
        grad_x_ptr
        + ((batch * chunks + position // chunk) * heads + hh[:, None]) * (chunk * head_dim)
        + position % chunk * head_dim
        + dd[None, :],
        mask=load_mask,
        other=0.0,
    )
    grad_residual = tl.load(
        grad_residual_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :], mask=load_mask, other=0.0
    )
    dt = tl.load(dt_ptr + (batch * valid_rows + position) * heads + hh, mask=hm & valid, other=0.0)
    d = tl.load(d_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    grad_hidden = (grad_x * dt[:, None] + grad_residual * d[:, None]).to(grad_hidden_ptr.dtype.element_ty)
    tl.store(
        grad_hidden_ptr + (batch * stride_hb + position * stride_hl) + hh[:, None] * stride_hh + dd[None, :],
        grad_hidden,
        mask=load_mask & valid,
    )


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim", "chunk"])
def _x_grad_dt_d(
    grad_x_ptr,
    grad_residual_ptr,
    hidden_ptr,
    grad_dt_ptr,
    grad_d_rows_ptr,
    valid_rows,
    padded_rows,
    heads,
    head_dim,
    chunk,
    stride_hb,
    stride_hl,
    stride_hh,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per unpadded (batch, position) row: ``dt``'s gradient sums ``grad_x`` against the
    # hidden states over the head dim, and ``D``'s gradient accumulates per row, the deterministic
    # first stage of its reduction over batch and position.
    row = tl.program_id(0).to(tl.int64)
    batch = row // valid_rows
    position = row % valid_rows
    chunks = padded_rows // chunk
    # The residual's gradient stays flat over the padded rows, the tail's own layout.
    padded_row = batch * padded_rows + position
    for h0 in tl.range(0, heads, HB):
        hh = h0 + tl.arange(0, HB)
        hm = hh < heads
        dd = tl.arange(0, BD)
        dm = dd < head_dim
        mask2d = hm[:, None] & dm[None, :]
        grad_x = tl.load(
            grad_x_ptr
            + ((batch * chunks + position // chunk) * heads + hh[:, None]) * (chunk * head_dim)
            + position % chunk * head_dim
            + dd[None, :],
            mask=mask2d,
            other=0.0,
        )
        grad_residual = tl.load(
            grad_residual_ptr + padded_row * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
            mask=mask2d,
            other=0.0,
        )
        hidden = tl.load(
            hidden_ptr + (batch * stride_hb + position * stride_hl) + hh[:, None] * stride_hh + dd[None, :],
            mask=mask2d,
            other=0.0,
        ).to(tl.float32)
        tl.store(grad_dt_ptr + row * heads + hh, tl.sum(grad_x * hidden, axis=1), mask=hm)
        tl.store(grad_d_rows_ptr + row * heads + hh, tl.sum(grad_residual * hidden, axis=1), mask=hm)


class _XResidual(torch.autograd.Function):
    """``x_residual``'s forward and backward; the module docstring says what the kernel replaces."""

    @staticmethod
    def forward(ctx, hidden, dt_proc, d, chunk_size):
        batch, valid_rows, heads, head_dim = hidden.shape
        padded_rows, _ = chunk_pad(valid_rows, chunk_size)
        x = torch.empty((batch, padded_rows, heads, head_dim), dtype=torch.float32, device=hidden.device)
        residual = torch.empty((batch, padded_rows, heads, head_dim), dtype=torch.float32, device=hidden.device)
        grid = (batch * padded_rows, triton.cdiv(heads, _HB))
        _x_residual_fwd[grid](
            hidden,
            dt_proc,
            d,
            x,
            residual,
            valid_rows,
            padded_rows,
            heads,
            head_dim,
            chunk_size,
            hidden.stride(0),
            hidden.stride(1),
            hidden.stride(2),
            BD=_BD,
            HB=_HB,
        )
        ctx.save_for_backward(hidden, dt_proc, d)
        ctx.padded_rows = padded_rows
        ctx.chunk_size = chunk_size
        return x, residual

    @staticmethod
    def backward(ctx, grad_x, grad_residual):
        hidden, dt_proc, d = ctx.saved_tensors
        batch, valid_rows, heads, head_dim = hidden.shape
        chunk_size = ctx.chunk_size
        grad_x = grad_x.contiguous()
        grad_residual = torch.zeros_like(grad_x) if grad_residual is None else grad_residual.contiguous()
        grad_hidden = torch.empty_like(hidden)
        grid = (batch * ctx.padded_rows, triton.cdiv(heads, _HB))
        _x_residual_bwd[grid](
            grad_x,
            grad_residual,
            dt_proc,
            d,
            grad_hidden,
            valid_rows,
            ctx.padded_rows,
            heads,
            head_dim,
            chunk_size,
            hidden.stride(0),
            hidden.stride(1),
            hidden.stride(2),
            BD=_BD,
            HB=_HB,
        )
        grad_dt = grad_d = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            grad_dt_rows = torch.empty((batch * valid_rows, heads), dtype=torch.float32, device=hidden.device)
            grad_d_rows = torch.empty((batch * valid_rows, heads), dtype=torch.float32, device=hidden.device)
            _x_grad_dt_d[(batch * valid_rows,)](
                grad_x,
                grad_residual,
                hidden,
                grad_dt_rows,
                grad_d_rows,
                valid_rows,
                ctx.padded_rows,
                heads,
                head_dim,
                chunk_size,
                hidden.stride(0),
                hidden.stride(1),
                hidden.stride(2),
                BD=_BD,
                HB=_HB,
            )
            if ctx.needs_input_grad[1]:
                grad_dt = grad_dt_rows.view(batch, valid_rows, heads)
            if ctx.needs_input_grad[2]:
                grad_d = grad_d_rows.sum(0).to(d.dtype)
        return (grad_hidden if ctx.needs_input_grad[0] else None), grad_dt, grad_d, None


def x_residual(hidden, dt_proc, d, chunk_size):
    """``x`` and ``residual`` in chunk layout, so the eager path's cast, pad and products are gone.

    One pass over the hidden states writes ``x = pad(hidden).float() * dt`` and the ``D`` residual
    straight into the layout the contractions read; ``x`` chunked, ``residual`` flat as the tail
    reads it.
    """
    if not hidden.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    hidden = hidden if hidden.is_contiguous() else hidden.contiguous()
    dt_proc = dt_proc if dt_proc.is_contiguous() else dt_proc.contiguous()
    d = d if d.is_contiguous() else d.contiguous()
    batch, valid_rows, heads, head_dim = hidden.shape
    x, residual = _XResidual.apply(hidden, dt_proc, d, chunk_size)
    padded_rows, chunks = chunk_pad(valid_rows, chunk_size)
    # ``x`` in the diagonal contraction's head-major chunk layout, as its bmm reads it;
    # ``residual`` flat, as the tail's add reads it.
    return x.view(batch, chunks, heads, chunk_size, head_dim), residual


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "trailing", "state", "chunk"])
def _cast_pad_fwd(src_ptr, out_ptr, valid_rows, padded_rows, trailing, state, chunk, BD: tl.constexpr):
    # B or C cast to float32 and padded straight into the G contraction's layout, [batch, chunk,
    # group, position, state], where the bmm reads the plane without a permute copy: one pass where
    # the eager path copies twice and einsum would copy again permuting into bmm form.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    in_chunk = position % chunk
    chunk_index = position // chunk
    chunks = padded_rows // chunk
    groups = trailing // state
    valid = position < valid_rows
    for t0 in tl.range(0, trailing, BD):
        tt = t0 + tl.arange(0, BD)
        tm = tt < trailing
        gg = tt // state
        nn = tt % state
        value = tl.load(src_ptr + (batch * valid_rows + position) * trailing + tt, mask=tm & valid, other=0.0).to(
            tl.float32
        )
        tl.store(
            out_ptr + (((batch * chunks + chunk_index) * groups + gg) * chunk + in_chunk) * state + nn,
            value,
            mask=tm,
        )


class _CastPad(torch.autograd.Function):
    """``cast_pad_chunks``'s forward and backward; the module docstring says what it replaces."""

    @staticmethod
    def forward(ctx, src, chunk_size):
        batch, valid_rows = src.shape[:2]
        if src.dim() != 4:
            raise ValueError("cast_pad_chunks takes B or C as [batch, rows, groups, state].")
        groups, state = src.shape[2:]
        trailing = groups * state
        padded_rows, _ = chunk_pad(valid_rows, chunk_size)
        out = torch.empty((batch, padded_rows, trailing), dtype=torch.float32, device=src.device)
        _cast_pad_fwd[(batch * padded_rows,)](
            src,
            out,
            valid_rows,
            padded_rows,
            trailing,
            state,
            chunk_size,
            BD=_BD,
        )
        ctx.save_for_backward(src)
        ctx.valid_rows = valid_rows
        ctx.padded_rows = padded_rows
        ctx.groups = groups
        ctx.state = state
        ctx.chunk_size = chunk_size
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (src,) = ctx.saved_tensors
        batch = src.shape[0]
        trailing = ctx.groups * ctx.state
        # The kernel wrote the contraction's [batch, chunk, group, position, state] order, and the
        # gradient arrives flat in that memory: back to row order, then the same slice and cast the
        # old backward made.
        grad = (
            grad_out.reshape(batch, -1, ctx.groups, ctx.chunk_size, ctx.state)
            .permute(0, 1, 3, 2, 4)
            .reshape(batch, ctx.padded_rows, trailing)[:, : ctx.valid_rows]
        )
        return grad.reshape(src.shape).to(src.dtype), None


def cast_pad_chunks(src, chunk_size):
    """B or C as float32 in the G contraction's layout, [batch, chunk, group, position, state],
    padded with zeros; the eager path's two copies are gone, and so is einsum's permute."""
    if not src.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    src = src if src.is_contiguous() else src.contiguous()
    batch, valid_rows, groups, state = src.shape
    out = _CastPad.apply(src, chunk_size)
    padded_rows, chunks = chunk_pad(valid_rows, chunk_size)
    return out.view(batch, chunks, groups, chunk_size, state)


# The state recurrence's tile over one head's flattened [head_dim, state] plane.
_SPN = 1024


@triton.jit(do_not_specialize=["chunks", "heads", "pn"])
def _state_fwd(
    a_ptr,
    prev_ptr,
    states_ptr,
    out_ptr,
    final_ptr,
    chunks,
    heads,
    pn,
    stride_ab,
    stride_ah,
    stride_ak,
    SPN: tl.constexpr,
):
    # One program per (batch, head, tile) of the state plane, walking the chunks once: the segment-sum
    # path's exp of the (chunks+1)^2 decay matrix contracts every chunk pair, while the states satisfy
    # the linear recurrence new[k] = exp(a_last[k-1]) * new[k-1] + joined[k] from the previous chunk's
    # state. joined[k] is previous at 0 and states[k-1] past it, so nothing is ever concatenated.
    # The wrappers guarantee contiguous states, previous and outputs, so the plane is flat here;
    # a_last is the cumsum's last column, read in stride.
    pid = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(pn, SPN)
    tile = pid % tiles
    bh = pid // tiles
    head = bh % heads
    batch = bh // heads
    offs = tile * SPN + tl.arange(0, SPN)
    om = offs < pn
    a_base = a_ptr + batch * stride_ab + head * stride_ah
    s = tl.load(prev_ptr + (batch * heads + head) * pn + offs, mask=om, other=0.0)
    tl.store(out_ptr + (batch * chunks * heads + head) * pn + offs, s, mask=om)
    for k in tl.range(1, chunks):
        decay = tl.exp(tl.load(a_base + (k - 1) * stride_ak))
        joined = tl.load(states_ptr + ((batch * chunks + (k - 1)) * heads + head) * pn + offs, mask=om, other=0.0)
        s = decay * s + joined
        tl.store(out_ptr + ((batch * chunks + k) * heads + head) * pn + offs, s, mask=om)
    decay = tl.exp(tl.load(a_base + (chunks - 1) * stride_ak))
    joined = tl.load(states_ptr + ((batch * chunks + (chunks - 1)) * heads + head) * pn + offs, mask=om, other=0.0)
    tl.store(final_ptr + (batch * heads + head) * pn + offs, decay * s + joined, mask=om)


@triton.jit(do_not_specialize=["chunks", "heads", "pn", "tiles"])
def _state_bwd(
    a_ptr,
    out_ptr,
    grad_out_ptr,
    grad_final_ptr,
    grad_states_ptr,
    grad_prev_ptr,
    grad_a_ptr,
    chunks,
    heads,
    pn,
    tiles,
    stride_ab,
    stride_ah,
    stride_ak,
    SPN: tl.constexpr,
):
    # The adjoint of the forward's recurrence: lambda[chunks] is the final state's gradient and
    # lambda[k-1] = grad[k-1] + exp(a_last[k-1]) * lambda[k], so one pass back over the chunks yields
    # the states' gradient lambda[k] at index k-1, the previous state's lambda[0], and the cumsum's
    # last column e[k] * <lambda[k], s[k-1]> row by row. Each tile's row lands in its own grad_a slot;
    # the wrapper sums the tiles, so no atomics and a deterministic order.
    pid = tl.program_id(0).to(tl.int64)
    tile = pid % tiles
    bh = pid // tiles
    head = bh % heads
    batch = bh // heads
    offs = tile * SPN + tl.arange(0, SPN)
    om = offs < pn
    a_base = a_ptr + batch * stride_ab + head * stride_ah
    lam = tl.load(grad_final_ptr + (batch * heads + head) * pn + offs, mask=om, other=0.0)
    for j in tl.range(0, chunks):
        k = chunks - j
        decay = tl.exp(tl.load(a_base + (k - 1) * stride_ak))
        s_prev = tl.load(out_ptr + ((batch * chunks + (k - 1)) * heads + head) * pn + offs, mask=om, other=0.0)
        tl.store(grad_a_ptr + pid * chunks + (k - 1), decay * tl.sum(lam * s_prev, 0))
        tl.store(grad_states_ptr + ((batch * chunks + (k - 1)) * heads + head) * pn + offs, lam, mask=om)
        gy = tl.load(grad_out_ptr + ((batch * chunks + (k - 1)) * heads + head) * pn + offs, mask=om, other=0.0)
        lam = gy + decay * lam
    tl.store(grad_prev_ptr + (batch * heads + head) * pn + offs, lam, mask=om)


class _StateRecurrence(torch.autograd.Function):
    """The inter-chunk state recurrence's forward and backward; the module docstring says what it replaces."""

    @staticmethod
    def forward(ctx, a_last, previous, states):
        batch, chunks, heads, head_dim, state_size = states.shape
        pn = head_dim * state_size
        out = torch.empty_like(states)
        final = torch.empty((batch, heads, head_dim, state_size), dtype=states.dtype, device=states.device)
        grid = (batch * heads * triton.cdiv(pn, _SPN),)
        _state_fwd[grid](
            a_last,
            previous,
            states,
            out,
            final,
            chunks,
            heads,
            pn,
            a_last.stride(0),
            a_last.stride(1),
            a_last.stride(2),
            SPN=_SPN,
        )
        ctx.save_for_backward(out, a_last)
        ctx.chunks, ctx.heads, ctx.pn = chunks, heads, pn
        return out, final

    @staticmethod
    def backward(ctx, grad_out, grad_final):
        out, a_last = ctx.saved_tensors
        chunks, heads, pn = ctx.chunks, ctx.heads, ctx.pn
        batch = grad_final.shape[0]
        tiles = triton.cdiv(pn, _SPN)
        grad_out = grad_out.contiguous()
        grad_final = grad_final if grad_final.is_contiguous() else grad_final.contiguous()
        grad_states = torch.empty_like(out)
        # The previous state is [batch, 1, heads, p, n]: the same flat layout the kernel writes, with
        # the gradient shaped like the input it answers.
        grad_prev = torch.empty((grad_final.shape[0], 1, *grad_final.shape[1:]), dtype=grad_final.dtype, device=grad_final.device)
        grad_a_rows = torch.empty((batch * heads * tiles, chunks), dtype=torch.float32, device=out.device)
        grid = (batch * heads * tiles,)
        _state_bwd[grid](
            a_last,
            out,
            grad_out,
            grad_final,
            grad_states,
            grad_prev,
            grad_a_rows,
            chunks,
            heads,
            pn,
            tiles,
            a_last.stride(0),
            a_last.stride(1),
            a_last.stride(2),
            SPN=_SPN,
        )
        # One row per (batch, head, tile): the tiles' partial dots sum into the cumsum's last column.
        grad_a = grad_a_rows.view(batch, heads, tiles, chunks).sum(2)
        return grad_a, grad_prev, grad_states


def state_recurrence(a_last, previous, states):
    """The states past each chunk and the final state, by the linear recurrence new[k] = exp(a_last[k-1])
    * new[k-1] + joined[k] over the chunks; ``a_last`` is the cumsum's last column, read in stride."""
    if not states.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    states = states if states.is_contiguous() else states.contiguous()
    previous = previous if previous.is_contiguous() else previous.contiguous()
    return _StateRecurrence.apply(a_last, previous, states)


def warm_nemotron_scan_kernels(device: torch.device) -> None:
    """Compile every kernel's binary before the first step, in the dtypes a step and the scan's
    tests pass: bf16 activations with float32 parameters, and float32 throughout. Shapes are runtime
    arguments, so the small warm-up tensors compile the binaries every sequence length runs."""
    if device.type != "cuda":
        return
    batch, valid_rows, heads, head_dim, groups, state, chunk = 2, 5, 2, 2, 2, 2, 4
    generator = torch.Generator(device="cpu").manual_seed(0)

    def like(shape, dtype):
        # The generator is a CPU one, so the sample is drawn on CPU and moved; randn refuses a
        # generator whose device differs from the tensor it fills.
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)

    for dt_dtype in (torch.float32, torch.bfloat16):
        hidden = like((batch, valid_rows, heads, head_dim), dt_dtype)
        dt = like((batch, valid_rows, heads), dt_dtype) - 3.0
        b = like((batch, valid_rows, groups, state), dt_dtype)
        bias = like((heads,), torch.float32)
        a = like((heads,), torch.float32)
        d = like((heads,), torch.float32)
        for softplus in (True, False):
            with torch.no_grad():
                dt_chain(dt, bias, a, softplus, (0.0, float("inf")), chunk)
            dt_proc = torch.empty((batch, valid_rows, heads), dtype=torch.float32, device=device)
            grad_dt_proc = like((batch, valid_rows, heads), torch.float32)
            _dt_chain_bwd[(batch * valid_rows,)](
                dt,
                bias,
                grad_dt_proc,
                dt_proc,
                valid_rows,
                heads,
                0.0,
                float("inf"),
                SOFTPLUS=softplus,
                HB=_HB,
            )
        padded_rows, _ = chunk_pad(valid_rows, chunk)
        with torch.no_grad():
            x_residual(hidden, dt.to(torch.float32), d, chunk)
            cast_pad_chunks(b, chunk)
        grad_x = torch.empty((batch, padded_rows, heads, head_dim), dtype=torch.float32, device=device)
        grad_residual = torch.zeros_like(grad_x)
        grad_hidden = torch.empty_like(hidden)
        _x_residual_bwd[(batch * padded_rows, triton.cdiv(heads, _HB))](
            grad_x,
            grad_residual,
            dt.to(torch.float32),
            d,
            grad_hidden,
            valid_rows,
            padded_rows,
            heads,
            head_dim,
            chunk,
            hidden.stride(0),
            hidden.stride(1),
            hidden.stride(2),
            BD=_BD,
            HB=_HB,
        )
        grad_dt_rows = torch.empty((batch * valid_rows, heads), dtype=torch.float32, device=device)
        grad_d_rows = torch.empty((batch * valid_rows, heads), dtype=torch.float32, device=device)
        _x_grad_dt_d[(batch * valid_rows,)](
            grad_x,
            grad_residual,
            hidden,
            grad_dt_rows,
            grad_d_rows,
            valid_rows,
            padded_rows,
            heads,
            head_dim,
            chunk,
            hidden.stride(0),
            hidden.stride(1),
            hidden.stride(2),
            BD=_BD,
            HB=_HB,
        )
    # The M producer and its backward run in float32 whatever the activations are, so one warm-up
    # covers every dtype.
    chunks, groups, heads_per_group = 1, 2, 2
    a_cumsum = like((batch, groups * heads_per_group, chunks, chunk), torch.float32)
    g = like((batch, chunks, groups, chunk, chunk), torch.float32)
    with torch.no_grad():
        m_producer(g, a_cumsum, groups, heads_per_group, chunk)
    grad_m = torch.empty((batch, chunks, groups * heads_per_group, chunk, chunk), dtype=torch.float32, device=device)
    grad_g = torch.empty_like(g)
    tiles = triton.cdiv(chunk, _ML) * triton.cdiv(chunk, _MS)
    _m_bwd_g[(batch * chunks * groups, tiles)](
        grad_m,
        a_cumsum,
        grad_g,
        chunks,
        groups,
        heads_per_group,
        chunk,
        a_cumsum.stride(0),
        a_cumsum.stride(1),
        a_cumsum.stride(2),
        a_cumsum.stride(3),
        BL=_ML,
        BS=_MS,
    )
    heads = groups * heads_per_group
    cs_rows = torch.empty((batch * chunks * heads, chunk), dtype=torch.float32, device=device)
    for out, row_pass in ((cs_rows, True), (cs_rows, False)):
        _m_bwd_cs[(batch * chunks * heads,)](
            grad_m,
            g,
            a_cumsum,
            out,
            chunks,
            groups,
            heads_per_group,
            chunk,
            a_cumsum.stride(0),
            a_cumsum.stride(1),
            a_cumsum.stride(2),
            a_cumsum.stride(3),
            ROW=row_pass,
            BL=_ML,
            BS=_MS,
        )
    # The decayed x and the output assembly run in float32 on the chunk layout, like M's producer.
    # valid_rows=5 with chunk=4 pads to 8, the same odd-length shape the scan's own paths exercise.
    padded_warm, chunks_warm = chunk_pad(valid_rows, chunk)
    a_cumsum_warm = torch.zeros((batch, groups * heads_per_group, chunks_warm, chunk), dtype=torch.float32, device=device)
    x_warm = torch.empty(
        (batch, chunks_warm, groups * heads_per_group, chunk, head_dim), dtype=torch.float32, device=device
    )
    with torch.no_grad():
        x_decay(x_warm, a_cumsum_warm, chunk, groups)
        output_assembly(
            x_warm,
            x_warm,
            x_warm,
            a_cumsum_warm,
            valid_rows,
            chunk,
            groups,
        )
    grad_x_warm = torch.empty_like(x_warm)
    grad_cs_rows = torch.empty((batch * padded_warm, groups * heads_per_group), dtype=torch.float32, device=device)
    _x_decay_bwd[(batch * padded_warm, triton.cdiv(groups * heads_per_group, _HB))](
        x_warm,
        x_warm,
        a_cumsum_warm,
        grad_x_warm,
        grad_cs_rows,
        padded_warm,
        groups * heads_per_group,
        head_dim,
        chunk,
        groups,
        a_cumsum_warm.stride(0),
        a_cumsum_warm.stride(1),
        a_cumsum_warm.stride(2),
        a_cumsum_warm.stride(3),
        BD=_BD,
        HB=_HB,
    )
    grad_y_warm = torch.empty_like(x_warm)
    grad_out_warm = torch.empty(
        (batch, valid_rows, groups * heads_per_group, head_dim), dtype=torch.float32, device=device
    )
    _output_bwd[(batch * padded_warm, triton.cdiv(groups * heads_per_group, _HB))](
        grad_out_warm,
        x_warm,
        a_cumsum_warm,
        grad_y_warm,
        grad_y_warm,
        grad_y_warm,
        grad_cs_rows,
        valid_rows,
        padded_warm,
        groups * heads_per_group,
        head_dim,
        chunk,
        groups,
        a_cumsum_warm.stride(0),
        a_cumsum_warm.stride(1),
        a_cumsum_warm.stride(2),
        a_cumsum_warm.stride(3),
        BD=_BD,
        HB=_HB,
    )
    # The state recurrence runs in float32 like M's producer, so one warm-up covers every dtype.
    # a_last is the cumsum's last column as a strided view, the shape the scan passes it in.
    a_last_warm = a_cumsum_warm[:, :, :, -1]
    states_warm = torch.empty((batch, chunks_warm, heads, head_dim, state), dtype=torch.float32, device=device)
    previous_warm = torch.zeros((batch, 1, heads, head_dim, state), dtype=torch.float32, device=device)
    with torch.no_grad():
        state_recurrence(a_last_warm, previous_warm, states_warm)
    grad_out_warm = torch.empty_like(states_warm)
    grad_final_warm = torch.empty((batch, heads, head_dim, state), dtype=torch.float32, device=device)
    grad_states_warm = torch.empty_like(states_warm)
    grad_prev_warm = torch.empty_like(grad_final_warm)
    warm_tiles = triton.cdiv(head_dim * state, _SPN)
    grad_a_rows_warm = torch.empty((batch * heads * warm_tiles, chunks_warm), dtype=torch.float32, device=device)
    _state_bwd[(batch * heads * warm_tiles,)](
        a_last_warm,
        states_warm,
        grad_out_warm,
        grad_final_warm,
        grad_states_warm,
        grad_prev_warm,
        grad_a_rows_warm,
        chunks_warm,
        heads,
        head_dim * state,
        warm_tiles,
        a_last_warm.stride(0),
        a_last_warm.stride(1),
        a_last_warm.stride(2),
        SPN=_SPN,
    )
    logger.info("Nemotron chunk-scan kernels warmed on %s", device)
