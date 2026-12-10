"""Fused elementwise regions of Nemotron-H's Mamba-2 chunk scan, as Triton kernels.

The scan's contractions stay in cuBLAS: what the fused path replaces are the elementwise chains the
plain path runs one kernel at a time, which at the row's sequence lengths are bound by launch and
memory traffic rather than math. Three regions, each an autograd Function with a Triton forward
and backward pair:

- ``dt_chain``: ``dt + dt_bias`` → softplus → clamp → float, with ``A * dt`` padded into chunk
  layout in the same pass. The plain path runs this chain in the activation's dtype; the kernel
  computes it in float32, the accuracy the ``.float()`` at its end already intends.
- ``x_residual``: ``x = pad(hidden).float() * dt`` and ``residual = D * pad(hidden).float()`` as
  one pass over the hidden states that writes both straight into chunk layout, so the plain path's
  float cast, pad and two products never materialize.
- ``cast_pad_chunks``: B or C cast to float32 and padded into chunk layout, replacing the plain
  path's cast and pad copies.

``HALO_FUSED_SCAN=0`` runs every region eagerly on CUDA too, for a GPU where a kernel fails to
build. Shapes are runtime arguments, not specializations: one binary per dtype serves every
sequence length, and ``warm_nemotron_scan_kernels`` compiles those binaries before the first step.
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
        if SOFTPLUS:
            s = tl.where(t > _SOFTPLUS_THRESHOLD, t, tl.log(1.0 + tl.exp(t)))
        else:
            s = t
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
            grad_out = grad_dt_proc.contiguous()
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
            grad_a = (grad_a_dt.contiguous() * dt_proc).sum((0, 1)).to(a.dtype)
        return grad_dt, grad_bias, grad_a, None, None, None, None


def dt_chain(dt, dt_bias, a, dt_softplus, dt_limit, chunk_size):
    """Processed ``dt`` and ``A * dt`` padded into chunk layout, in one pass over both."""
    if not dt.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    dt = dt if dt.is_contiguous() else dt.contiguous()
    dt_bias = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
    a = a if a.is_contiguous() else a.contiguous()
    return _DtChain.apply(dt, dt_bias, a, bool(dt_softplus), float(dt_limit[0]), float(dt_limit[1]), chunk_size)


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim"])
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
    stride_hb,
    stride_hl,
    stride_hh,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # One program per (batch, position, head block). The pad positions load nothing and write zeros,
    # so the chunk layout the contractions read needs no eager pad.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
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
        x_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
        hidden * dt[:, None],
        mask=store_mask,
    )
    tl.store(
        residual_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
        d[:, None] * hidden,
        mask=store_mask,
    )


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim"])
def _x_residual_bwd(
    grad_x_ptr,
    grad_residual_ptr,
    hidden_ptr,
    dt_ptr,
    d_ptr,
    grad_hidden_ptr,
    valid_rows,
    padded_rows,
    heads,
    head_dim,
    stride_hb,
    stride_hl,
    stride_hh,
    BD: tl.constexpr,
    HB: tl.constexpr,
):
    # ``hidden``'s gradient carries both products' gradients back through their factors, one pass
    # over the padded layout whose store keeps to the valid positions.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    valid = position < valid_rows
    hh = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hh < heads
    dd = tl.arange(0, BD)
    dm = dd < head_dim
    load_mask = hm[:, None] & dm[None, :]
    grad_x = tl.load(
        grad_x_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :], mask=load_mask, other=0.0
    )
    grad_residual = tl.load(
        grad_residual_ptr + row * heads * head_dim + hh[:, None] * head_dim + dd[None, :], mask=load_mask, other=0.0
    )
    hidden = tl.load(
        hidden_ptr + (batch * stride_hb + position * stride_hl) + hh[:, None] * stride_hh + dd[None, :],
        mask=load_mask & valid,
        other=0.0,
    ).to(tl.float32)
    dt = tl.load(dt_ptr + (batch * valid_rows + position) * heads + hh, mask=hm & valid, other=0.0)
    d = tl.load(d_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    grad_hidden = (grad_x * dt + grad_residual * d[:, None]).to(hidden_ptr.dtype.element_ty)
    tl.store(
        grad_hidden_ptr + (batch * stride_hb + position * stride_hl) + hh[:, None] * stride_hh + dd[None, :],
        grad_hidden,
        mask=load_mask & valid,
    )


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "heads", "head_dim"])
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
    padded_row = batch * padded_rows + position
    for h0 in tl.range(0, heads, HB):
        hh = h0 + tl.arange(0, HB)
        hm = hh < heads
        dd = tl.arange(0, BD)
        dm = dd < head_dim
        mask2d = hm[:, None] & dm[None, :]
        grad_x = tl.load(
            grad_x_ptr + padded_row * heads * head_dim + hh[:, None] * head_dim + dd[None, :],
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
            hidden.stride(0),
            hidden.stride(1),
            hidden.stride(2),
            BD=_BD,
            HB=_HB,
        )
        ctx.save_for_backward(hidden, dt_proc, d)
        ctx.padded_rows = padded_rows
        return x, residual

    @staticmethod
    def backward(ctx, grad_x, grad_residual):
        hidden, dt_proc, d = ctx.saved_tensors
        batch, valid_rows, heads, head_dim = hidden.shape
        grad_x = grad_x.contiguous()
        if grad_residual is None:
            grad_residual = torch.zeros_like(grad_x)
        else:
            grad_residual = grad_residual.contiguous()
        grad_hidden = torch.empty_like(hidden)
        grid = (batch * ctx.padded_rows, triton.cdiv(heads, _HB))
        _x_residual_bwd[grid](
            grad_x,
            grad_residual,
            hidden,
            dt_proc,
            d,
            grad_hidden,
            valid_rows,
            ctx.padded_rows,
            heads,
            head_dim,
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
    """``x`` and ``residual`` in chunk layout, so the eager path's cast, pad and products are gone."""
    if not hidden.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    hidden = hidden if hidden.is_contiguous() else hidden.contiguous()
    dt_proc = dt_proc if dt_proc.is_contiguous() else dt_proc.contiguous()
    d = d if d.is_contiguous() else d.contiguous()
    batch, valid_rows, heads, head_dim = hidden.shape
    x, residual = _XResidual.apply(hidden, dt_proc, d, chunk_size)
    padded_rows, chunks = chunk_pad(valid_rows, chunk_size)
    return (
        x.view(batch, chunks, chunk_size, heads, head_dim),
        residual.view(batch, chunks, chunk_size, heads, head_dim),
    )


@triton.jit(do_not_specialize=["valid_rows", "padded_rows", "trailing"])
def _cast_pad_fwd(src_ptr, out_ptr, valid_rows, padded_rows, trailing, BD: tl.constexpr):
    # B or C cast to float32 and padded into chunk layout: one pass where the eager path copies
    # twice, once for the cast and once for the pad.
    row = tl.program_id(0).to(tl.int64)
    batch = row // padded_rows
    position = row % padded_rows
    valid = position < valid_rows
    for t0 in tl.range(0, trailing, BD):
        tt = t0 + tl.arange(0, BD)
        tm = tt < trailing
        value = tl.load(src_ptr + (batch * valid_rows + position) * trailing + tt, mask=tm & valid, other=0.0).to(
            tl.float32
        )
        tl.store(out_ptr + row * trailing + tt, value, mask=tm)


class _CastPad(torch.autograd.Function):
    """``cast_pad_chunks``'s forward and backward; the module docstring says what it replaces."""

    @staticmethod
    def forward(ctx, src, chunk_size):
        batch, valid_rows = src.shape[:2]
        trailing = 1
        for size in src.shape[2:]:
            trailing *= size
        padded_rows, _ = chunk_pad(valid_rows, chunk_size)
        out = torch.empty((batch, padded_rows, trailing), dtype=torch.float32, device=src.device)
        _cast_pad_fwd[(batch * padded_rows,)](
            src,
            out,
            valid_rows,
            padded_rows,
            trailing,
            BD=_BD,
        )
        ctx.save_for_backward(src)
        ctx.valid_rows = valid_rows
        ctx.padded_rows = padded_rows
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (src,) = ctx.saved_tensors
        batch = src.shape[0]
        trailing = 1
        for size in src.shape[2:]:
            trailing *= size
        grad = grad_out.reshape(batch, ctx.padded_rows, trailing)[:, : ctx.valid_rows]
        return grad.reshape(src.shape).to(src.dtype), None


def cast_pad_chunks(src, chunk_size):
    """B or C as float32 in chunk layout, padded with zeros; the eager path's two copies are gone."""
    if not src.is_cuda:
        raise ValueError("The fused chunk-scan regions run on CUDA; the eager path is the CPU reference.")
    src = src if src.is_contiguous() else src.contiguous()
    batch, valid_rows = src.shape[:2]
    out = _CastPad.apply(src, chunk_size)
    padded_rows, chunks = chunk_pad(valid_rows, chunk_size)
    return out.view(batch, chunks, chunk_size, *src.shape[2:])


def warm_nemotron_scan_kernels(device: torch.device) -> None:
    """Compile every kernel's binary before the first step, in the dtypes a step and the scan's
    tests pass: bf16 activations with float32 parameters, and float32 throughout. Shapes are runtime
    arguments, so the small warm-up tensors compile the binaries every sequence length runs."""
    if device.type != "cuda":
        return
    batch, valid_rows, heads, head_dim, groups, state, chunk = 2, 5, 2, 2, 2, 2, 4
    generator = torch.Generator(device="cpu").manual_seed(0)

    def like(shape, dtype):
        return torch.randn(shape, generator=generator, dtype=torch.float32, device=device).to(dtype)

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
            hidden,
            dt.to(torch.float32),
            d,
            grad_hidden,
            valid_rows,
            padded_rows,
            heads,
            head_dim,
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
            hidden.stride(0),
            hidden.stride(1),
            hidden.stride(2),
            BD=_BD,
            HB=_HB,
        )
    logger.info("Nemotron chunk-scan kernels warmed on %s", device)
