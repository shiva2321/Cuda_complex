"""Functional PyTorch API backed by fused CUDA 13.5 cplx_ops kernels via zero-copy DLPack."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import supports_bf16_tensor_cores, use_cuda_native


@contextmanager
def _matmul_precision_scope(*, allow_tf32: bool | None = None, fp16_reduced: bool | None = None) -> Iterator[None]:
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_fp16 = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        if allow_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if fp16_reduced is not None:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = fp16_reduced
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = old_fp16

_SUPPORTED_NATIVE_COMPLEX = (torch.complex32, torch.complex64, torch.complex128)


def is_cbf16(z: torch.Tensor) -> bool:
    return z.dtype == torch.bfloat16 and z.ndim >= 1 and z.shape[-1] == 2


def is_complex_like(z: torch.Tensor) -> bool:
    return z.dtype in _SUPPORTED_NATIVE_COMPLEX or is_cbf16(z)


def _current_stream_info(device: torch.device) -> tuple[int, int | None]:
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    # DLPack stream=None avoids redundant cross-stream event sync on legacy default stream (ptr==0)
    dl_stream = None if stream_ptr == 0 else stream_ptr
    return stream_ptr, dl_stream


def _cap(t: torch.Tensor | None, dl_stream: int | None) -> Any:
    if t is None:
        return None
    td = t.detach()
    if td.is_conj():
        td = td.resolve_conj().contiguous()
    if dl_stream is None:
        return td.__dlpack__()
    return td.__dlpack__(stream=dl_stream)


def _logical_shape(z: torch.Tensor) -> tuple[int, ...]:
    if is_cbf16(z):
        return tuple(z.shape[:-1])
    return tuple(z.shape)


def _ensure_complex_contiguous(z: torch.Tensor, name: str) -> torch.Tensor:
    if not is_complex_like(z):
        raise TypeError(f"{name} must be complex32/complex64/complex128 or bfloat16 (..., 2); got {z.dtype} {tuple(z.shape)}")
    if not z.is_cuda:
        raise ValueError(f"{name} must be on a CUDA device")
    if z.is_conj():
        z = z.resolve_conj()
    return z.contiguous()


class _ModReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        bc = bias.contiguous()
        out = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        load_native().modrelu_fwd(_cap(zc, dl_s), _cap(bc, dl_s), _cap(out, dl_s), float(eps), stream_ptr)
        ctx.save_for_backward(zc, bc)
        ctx.eps = float(eps)
        ctx.bias_shape = tuple(bias.shape)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        zc, bc = ctx.saved_tensors
        goc = grad_out.contiguous()
        gz = torch.empty_like(zc) if ctx.needs_input_grad[0] else None
        if gz is None:
            # Need scratch buffer only if bias grad requested without input grad
            gz_buf = torch.empty_like(zc)
        else:
            gz_buf = gz
        gb_flat = torch.empty(bc.numel(), dtype=bc.dtype, device=bc.device) if ctx.needs_input_grad[1] else None
        stream_ptr, dl_s = _current_stream_info(zc.device)
        load_native().modrelu_bwd(
            _cap(goc, dl_s), _cap(zc, dl_s), _cap(bc, dl_s),
            _cap(gz_buf, dl_s), _cap(gb_flat, dl_s), ctx.eps, stream_ptr
        )
        gb = gb_flat.view(ctx.bias_shape) if gb_flat is not None else None
        return gz, gb, None


class _CardioidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, eps: float) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        load_native().cardioid_fwd(_cap(zc, dl_s), _cap(out, dl_s), float(eps), stream_ptr)
        ctx.save_for_backward(zc)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (zc,) = ctx.saved_tensors
        goc = grad_out.contiguous()
        gz = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        load_native().cardioid_bwd(_cap(goc, dl_s), _cap(zc, dl_s), _cap(gz, dl_s), ctx.eps, stream_ptr)
        return gz, None


class _UnaryActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, op_name: str) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        native = load_native()
        getattr(native, f"{op_name}_fwd")(_cap(zc, dl_s), _cap(out, dl_s), stream_ptr)
        ctx.save_for_backward(zc)
        ctx.op_name = op_name
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (zc,) = ctx.saved_tensors
        goc = grad_out.contiguous()
        gz = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        native = load_native()
        getattr(native, f"{ctx.op_name}_bwd")(_cap(goc, dl_s), _cap(zc, dl_s), _cap(gz, dl_s), stream_ptr)
        return gz, None


class _RotaryFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        cc = cos_t.contiguous()
        sc = sin_t.contiguous()
        out = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        load_native().rotary_fwd(_cap(zc, dl_s), _cap(cc, dl_s), _cap(sc, dl_s), _cap(out, dl_s), stream_ptr)
        ctx.save_for_backward(zc, cc, sc)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        zc, cc, sc = ctx.saved_tensors
        goc = grad_out.contiguous()
        gz = torch.empty_like(zc)
        stream_ptr, dl_s = _current_stream_info(zc.device)
        load_native().rotary_bwd(_cap(goc, dl_s), _cap(zc, dl_s), _cap(cc, dl_s), _cap(sc, dl_s), _cap(gz, dl_s), stream_ptr)
        return gz, None, None


class _ComplexLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        gamma: torch.Tensor | None,
        beta: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        gc = gamma.contiguous() if gamma is not None else None
        bc = beta.contiguous() if beta is not None else None
        lshape = _logical_shape(xc)
        d = lshape[-1]
        m = (xc.numel() // (2 * d if is_cbf16(xc) else d)) if d > 0 else 0
        out = torch.empty_like(xc)
        need_bwd = any(ctx.needs_input_grad[:3])
        mean = torch.empty(m, dtype=torch.complex64, device=xc.device) if need_bwd else None
        w = torch.empty((m, 3), dtype=torch.float32, device=xc.device) if need_bwd else None
        stream_ptr, dl_s = _current_stream_info(xc.device)
        load_native().layernorm_fwd(
            _cap(xc, dl_s), _cap(gc, dl_s), _cap(bc, dl_s),
            _cap(out, dl_s), _cap(mean, dl_s), _cap(w, dl_s), float(eps), stream_ptr
        )
        if need_bwd:
            ctx.save_for_backward(xc, mean, w, gc)
        ctx.has_gamma = gamma is not None
        ctx.has_beta = beta is not None
        ctx.d = d
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        xc, mean, w, gc = ctx.saved_tensors
        goc = grad_out.contiguous()
        gx = torch.empty_like(xc)
        gg = torch.empty((ctx.d, 3), dtype=torch.float32, device=xc.device) if (ctx.has_gamma and ctx.needs_input_grad[1]) else None
        if ctx.has_beta and ctx.needs_input_grad[2]:
            gb = torch.empty((ctx.d, 2), dtype=torch.bfloat16, device=xc.device) if is_cbf16(xc) else torch.empty(ctx.d, dtype=xc.dtype, device=xc.device)
        else:
            gb = None
        stream_ptr, dl_s = _current_stream_info(xc.device)
        load_native().layernorm_bwd(
            _cap(goc, dl_s), _cap(xc, dl_s), _cap(mean, dl_s), _cap(w, dl_s), _cap(gc, dl_s),
            _cap(gx, dl_s), _cap(gg, dl_s), _cap(gb, dl_s), stream_ptr
        )
        return gx if ctx.needs_input_grad[0] else None, gg, gb, None


class _ComplexRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, gamma: torch.Tensor | None, eps: float) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        gc = gamma.contiguous() if gamma is not None else None
        lshape = _logical_shape(xc)
        d = lshape[-1]
        m = (xc.numel() // (2 * d if is_cbf16(xc) else d)) if d > 0 else 0
        out = torch.empty_like(xc)
        need_bwd = any(ctx.needs_input_grad[:2])
        inv_rms = torch.empty(m, dtype=torch.float32, device=xc.device) if need_bwd else None
        stream_ptr, dl_s = _current_stream_info(xc.device)
        load_native().rmsnorm_fwd(
            _cap(xc, dl_s), _cap(gc, dl_s), _cap(out, dl_s), _cap(inv_rms, dl_s), float(eps), stream_ptr
        )
        if need_bwd:
            ctx.save_for_backward(xc, inv_rms, gc)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        xc, inv_rms, gc = ctx.saved_tensors
        goc = grad_out.contiguous()
        gx = torch.empty_like(xc)
        gg = torch.empty_like(gc) if (gc is not None and ctx.needs_input_grad[1]) else None
        stream_ptr, dl_s = _current_stream_info(xc.device)
        load_native().rmsnorm_bwd(
            _cap(goc, dl_s), _cap(xc, dl_s), _cap(inv_rms, dl_s), _cap(gc, dl_s),
            _cap(gx, dl_s), _cap(gg, dl_s), stream_ptr
        )
        return gx if ctx.needs_input_grad[0] else None, gg, None


class _ComplexDiagScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, u: torch.Tensor, h0: torch.Tensor | None, t_inner: bool) -> torch.Tensor:
        ac = _ensure_complex_contiguous(a, "a")
        uc = _ensure_complex_contiguous(u, "u")
        h0c = _ensure_complex_contiguous(h0, "h0") if h0 is not None else None
        out = torch.empty_like(ac)
        stream_ptr, dl_s = _current_stream_info(ac.device)
        load_native().diag_scan_fwd(
            _cap(ac, dl_s), _cap(uc, dl_s), _cap(h0c, dl_s), _cap(out, dl_s), int(bool(t_inner)), stream_ptr
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(ac, out, h0c)
        ctx.t_inner = bool(t_inner)
        return out

    @staticmethod
    def backward(ctx: Any, grad_h: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        ac, out, h0c = ctx.saved_tensors
        ghc = grad_h.contiguous()
        ga = torch.empty_like(ac)
        gu = torch.empty_like(ac)
        gh0 = torch.empty_like(h0c) if (h0c is not None and ctx.needs_input_grad[2]) else None
        stream_ptr, dl_s = _current_stream_info(ac.device)
        load_native().diag_scan_bwd(
            _cap(ac, dl_s), _cap(out, dl_s), _cap(h0c, dl_s), _cap(ghc, dl_s),
            _cap(ga, dl_s), _cap(gu, dl_s), _cap(gh0, dl_s), int(ctx.t_inner), stream_ptr
        )
        return (
            ga if ctx.needs_input_grad[0] else None,
            gu if ctx.needs_input_grad[1] else None,
            gh0,
            None,
        )


def split_to_planar(z: torch.Tensor, real_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    if not use_cuda_native(z):
        return _cpu.split_to_planar(z, real_dtype)
    zc = _ensure_complex_contiguous(z, "z")
    lshape = _logical_shape(zc)
    out_re = torch.empty(lshape, dtype=real_dtype, device=zc.device)
    out_im = torch.empty(lshape, dtype=real_dtype, device=zc.device)
    stream_ptr, dl_s = _current_stream_info(zc.device)
    load_native().split_to_planar(_cap(zc, dl_s), _cap(out_re, dl_s), _cap(out_im, dl_s), stream_ptr)
    return out_re, out_im


def combine_4m(
    p_rr: torch.Tensor,
    p_ii: torch.Tensor,
    p_ri: torch.Tensor,
    p_ir: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    cbf16_out: bool = False,
) -> torch.Tensor:
    if not use_cuda_native(p_rr):
        return _cpu.combine_4m(p_rr, p_ii, p_ri, p_ir, out_dtype, bias=bias, cbf16_out=cbf16_out)
    shape = p_rr.shape
    if cbf16_out:
        out = torch.empty((*shape, 2), dtype=torch.bfloat16, device=p_rr.device)
    else:
        out = torch.empty(shape, dtype=out_dtype, device=p_rr.device)
    bc = bias.contiguous() if bias is not None else None
    stream_ptr, dl_s = _current_stream_info(p_rr.device)
    load_native().combine_4m(
        _cap(p_rr.contiguous(), dl_s),
        _cap(p_ii.contiguous(), dl_s),
        _cap(p_ri.contiguous(), dl_s),
        _cap(p_ir.contiguous(), dl_s),
        _cap(bc, dl_s),
        _cap(out, dl_s),
        stream_ptr,
    )
    return out


class _Complex4MLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        real_dtype: torch.dtype,
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        wc = _ensure_complex_contiguous(weight, "weight")
        bc = _ensure_complex_contiguous(bias, "bias") if bias is not None else None
        xr, xi = split_to_planar(xc, real_dtype)
        wr, wi = split_to_planar(wc, real_dtype)
        wt_r, wt_i = wr.t(), wi.t()
        p_rr = torch.matmul(xr, wt_r)
        p_ii = torch.matmul(xi, wt_i)
        p_ri = torch.matmul(xr, wt_i)
        p_ir = torch.matmul(xi, wt_r)
        out = combine_4m(p_rr, p_ii, p_ri, p_ir, xc.dtype, bias=bc, cbf16_out=is_cbf16(xc))
        ctx.save_for_backward(xr, xi, wr, wi)
        ctx.x_dtype = xc.dtype
        ctx.w_dtype = wc.dtype
        ctx.x_is_cbf16 = is_cbf16(xc)
        ctx.w_is_cbf16 = is_cbf16(wc)
        ctx.has_bias = bias is not None
        ctx.real_dtype = real_dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        xr, xi, wr, wi = ctx.saved_tensors
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        gr, gi = split_to_planar(goc, ctx.real_dtype)

        gx = None
        if ctx.needs_input_grad[0]:
            # grad_x = grad_out @ conj(weight)
            neg_wi = -wi
            dx_rr = torch.matmul(gr, wr)
            dx_ii = torch.matmul(gi, neg_wi)
            dx_ri = torch.matmul(gr, neg_wi)
            dx_ir = torch.matmul(gi, wr)
            gx = combine_4m(dx_rr, dx_ii, dx_ri, dx_ir, ctx.x_dtype, cbf16_out=ctx.x_is_cbf16)

        gw = None
        if ctx.needs_input_grad[1]:
            # grad_w = grad_out_2d^T @ conj(x_2d)
            k = xr.shape[-1]
            n = wr.shape[0]
            gr2 = gr.reshape(-1, n)
            gi2 = gi.reshape(-1, n)
            xr2 = xr.reshape(-1, k)
            neg_xi2 = -xi.reshape(-1, k)
            grt = gr2.t()
            git = gi2.t()
            dw_rr = torch.matmul(grt, xr2)
            dw_ii = torch.matmul(git, neg_xi2)
            dw_ri = torch.matmul(grt, neg_xi2)
            dw_ir = torch.matmul(git, xr2)
            gw = combine_4m(dw_rr, dw_ii, dw_ri, dw_ir, ctx.w_dtype, cbf16_out=ctx.w_is_cbf16)

        gb = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            reduce_dims = tuple(range(goc.ndim - (2 if ctx.x_is_cbf16 else 1)))
            if reduce_dims:
                gb = goc.sum(dim=reduce_dims)
            else:
                gb = goc.clone()
        return gx, gw, gb, None


def modrelu(z: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.modrelu(z, bias, eps=eps)
    return _ModReLUFn.apply(z, bias, eps)


def cardioid(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.cardioid(z, eps=eps)
    return _CardioidFn.apply(z, eps)


def zrelu(z: torch.Tensor) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.zrelu(z)
    return _UnaryActFn.apply(z, "zrelu")


def crelu(z: torch.Tensor) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.crelu(z)
    return _UnaryActFn.apply(z, "crelu")


def rotary(z: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.rotary(z, cos_t, sin_t)
    return _RotaryFn.apply(z, cos_t, sin_t)


def complex_layernorm(
    x: torch.Tensor,
    gamma: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if not use_cuda_native(x) or x.dtype == torch.cdouble:
        return _cpu.complex_layernorm(x, gamma, beta, eps=eps)
    return _ComplexLayerNormFn.apply(x, gamma, beta, eps)


def complex_rmsnorm(
    x: torch.Tensor,
    gamma: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if not use_cuda_native(x) or x.dtype == torch.cdouble:
        return _cpu.complex_rmsnorm(x, gamma, eps=eps)
    return _ComplexRMSNormFn.apply(x, gamma, eps)


def complex_diag_scan(
    a: torch.Tensor,
    u: torch.Tensor,
    h0: torch.Tensor | None = None,
    t_inner: bool = False,
) -> torch.Tensor:
    if not use_cuda_native(a):
        return _cpu.complex_diag_scan(a, u, h0, t_inner=t_inner)
    return _ComplexDiagScanFn.apply(a, u, h0, t_inner)


class _SelectiveComplexScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        r_raw: torch.Tensor,
        dtheta_raw: torch.Tensor,
        i_raw: torch.Tensor,
        base_omega: torch.Tensor,
        v_in: torch.Tensor,
        h0: torch.Tensor | None,
        r_min: float,
        r_max: float,
        theta_scale: float,
    ) -> torch.Tensor:
        rr = r_raw.to(torch.float32).contiguous()
        dt = dtheta_raw.to(torch.float32).contiguous()
        ir = i_raw.to(torch.float32).contiguous()
        bo = base_omega.to(torch.float32).contiguous()
        vc = _ensure_complex_contiguous(v_in, "v_in")
        h0c = _ensure_complex_contiguous(h0, "h0") if h0 is not None else None
        out = torch.empty_like(vc)
        sp, ds = _current_stream_info(vc.device)
        load_native().selective_scan_fwd(
            _cap(rr, ds), _cap(dt, ds), _cap(ir, ds), _cap(bo, ds), _cap(vc, ds),
            _cap(h0c, ds), _cap(out, ds), float(r_min), float(r_max), float(theta_scale), sp,
        )
        if any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(rr, dt, ir, bo, vc, out, h0c)
        ctx.params = (float(r_min), float(r_max), float(theta_scale))
        ctx.in_dtypes = (r_raw.dtype, dtheta_raw.dtype, i_raw.dtype, base_omega.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, grad_h: torch.Tensor):
        rr, dt, ir, bo, vc, out, h0c = ctx.saved_tensors
        ghc = _ensure_complex_contiguous(grad_h, "grad_h")
        gr = torch.empty_like(rr)
        gdt = torch.empty_like(dt)
        gi = torch.empty_like(ir)
        gbo = torch.empty_like(bo) if ctx.needs_input_grad[3] else None
        gv = torch.empty_like(vc)
        gh0 = torch.empty_like(h0c) if (h0c is not None and ctx.needs_input_grad[5]) else None
        r_min, r_max, theta_scale = ctx.params
        sp, ds = _current_stream_info(vc.device)
        load_native().selective_scan_bwd(
            _cap(rr, ds), _cap(dt, ds), _cap(ir, ds), _cap(bo, ds), _cap(vc, ds),
            _cap(out, ds), _cap(h0c, ds), _cap(ghc, ds),
            _cap(gr, ds), _cap(gdt, ds), _cap(gi, ds), _cap(gbo, ds), _cap(gv, ds), _cap(gh0, ds),
            r_min, r_max, theta_scale, sp,
        )
        dr_dt, ddt_dt, di_dt, dbo_dt = ctx.in_dtypes
        return (
            gr.to(dr_dt) if ctx.needs_input_grad[0] else None,
            gdt.to(ddt_dt) if ctx.needs_input_grad[1] else None,
            gi.to(di_dt) if ctx.needs_input_grad[2] else None,
            gbo.to(dbo_dt) if gbo is not None else None,
            gv if ctx.needs_input_grad[4] else None,
            gh0,
            None,
            None,
            None,
        )


def selective_complex_scan(
    r_raw: torch.Tensor,
    dtheta_raw: torch.Tensor,
    i_raw: torch.Tensor,
    base_omega: torch.Tensor,
    v_in: torch.Tensor,
    h0: torch.Tensor | None = None,
    r_min: float = 0.05,
    r_max: float = 0.995,
    theta_scale: float = 1.5707963267948966,
) -> torch.Tensor:
    """Fused Selective Complex Wave SSM recurrence h_t = a_t * h_{t-1} + scale_t * v_in_t.

    Fuses sigmoid damping ``r_t = r_min + (r_max - r_min) * sigmoid(r_raw)``,
    resonant frequency ``theta_t = base_omega + theta_scale * tanh(dtheta_raw)``,
    polar transition ``a_t = r_t * exp(i * theta_t)``, energy-preserving drive
    ``scale_t = sqrt(max(1 - r_t^2, 1e-4)) * sigmoid(i_raw)``, and the parallel/coalesced
    complex recurrence into a single CUDA kernel forward & backward.
    """
    if not use_cuda_native(v_in) or v_in.dtype == torch.cdouble:
        return _cpu.selective_complex_scan(
            r_raw, dtheta_raw, i_raw, base_omega, v_in, h0=h0,
            r_min=r_min, r_max=r_max, theta_scale=theta_scale,
        )
    return _SelectiveComplexScanFn.apply(
        r_raw, dtheta_raw, i_raw, base_omega, v_in, h0, float(r_min), float(r_max), float(theta_scale)
    )


def combine_3m(
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    cbf16_out: bool = False,
) -> torch.Tensor:
    if not use_cuda_native(p1):
        return _cpu.combine_3m(p1, p2, p3, out_dtype, bias=bias, cbf16_out=cbf16_out)
    shape = p1.shape
    if cbf16_out:
        out = torch.empty((*shape, 2), dtype=torch.bfloat16, device=p1.device)
    else:
        out = torch.empty(shape, dtype=out_dtype, device=p1.device)
    bc = bias.contiguous() if bias is not None else None
    stream_ptr, dl_s = _current_stream_info(p1.device)
    load_native().combine_3m(
        _cap(p1.contiguous(), dl_s),
        _cap(p2.contiguous(), dl_s),
        _cap(p3.contiguous(), dl_s),
        _cap(bc, dl_s),
        _cap(out, dl_s),
        stream_ptr,
    )
    return out


def split_3m(z: torch.Tensor, real_dtype: torch.dtype, conj: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not use_cuda_native(z):
        return _cpu.split_3m(z, real_dtype, conj=conj)
    zc = _ensure_complex_contiguous(z, "z")
    lshape = _logical_shape(zc)
    r = torch.empty(lshape, dtype=real_dtype, device=zc.device)
    i = torch.empty(lshape, dtype=real_dtype, device=zc.device)
    s = torch.empty(lshape, dtype=real_dtype, device=zc.device)
    stream_ptr, dl_s = _current_stream_info(zc.device)
    load_native().split_3m(_cap(zc, dl_s), _cap(r, dl_s), _cap(i, dl_s), _cap(s, dl_s), int(bool(conj)), stream_ptr)
    return r, i, s


class _Split3MFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, real_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.in_dtype = z.dtype
        ctx.in_cbf16 = is_cbf16(z)
        return split_3m(z, real_dtype, conj=False)

    @staticmethod
    def backward(ctx: Any, dr: torch.Tensor, di: torch.Tensor, ds: torch.Tensor) -> tuple[torch.Tensor, None]:
        gr = (dr.float() + ds.float())
        gi = (di.float() + ds.float())
        if ctx.in_cbf16:
            return torch.stack((gr, gi), dim=-1).to(torch.bfloat16), None
        return torch.complex(gr, gi).to(ctx.in_dtype), None


def _reshape_bias_for_reduce_dims(
    bias: torch.Tensor | None,
    out_ndim: int,
    cbf16_out: bool,
    bias_reduce_dims: tuple[int, ...] | None,
) -> torch.Tensor | None:
    """Reshape a 1D channel/feature bias tensor to broadcast cleanly across `bias_reduce_dims`."""
    if bias is None or bias_reduce_dims is None:
        return bias
    if bias.ndim == (2 if cbf16_out else 1) and bias.shape[0] > 1:
        bshape = [bias.shape[0] if d not in bias_reduce_dims else 1 for d in range(out_ndim)]
        if cbf16_out:
            bshape.append(2)
        return bias.reshape(bshape)
    return bias


class _Combine3MFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        p1: torch.Tensor,
        p2: torch.Tensor,
        p3: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        cbf16_out: bool,
        bias_reduce_dims: tuple[int, ...] | None,
    ) -> torch.Tensor:
        ctx.has_bias = bias is not None
        ctx.r_dtype = p1.dtype
        ctx.bias_reduce_dims = bias_reduce_dims
        bias_arg = _reshape_bias_for_reduce_dims(bias, p1.ndim, cbf16_out, bias_reduce_dims)
        return combine_3m(p1, p2, p3, out_dtype, bias=bias_arg, cbf16_out=cbf16_out)

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        gr, gi = split_to_planar(grad_out, ctx.r_dtype)
        dp1 = gr - gi if ctx.needs_input_grad[0] else None
        dp2 = -(gr + gi) if ctx.needs_input_grad[1] else None
        dp3 = gi if ctx.needs_input_grad[2] else None
        db = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            goc = _ensure_complex_contiguous(grad_out, "grad_out")
            if ctx.bias_reduce_dims:
                db = goc.sum(dim=ctx.bias_reduce_dims)
            else:
                db = goc.clone()
        return dp1, dp2, dp3, db, None, None, None


class _Split2MFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, real_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.in_dtype = z.dtype
        ctx.in_cbf16 = is_cbf16(z)
        return split_to_planar(z, real_dtype)

    @staticmethod
    def backward(ctx: Any, dr: torch.Tensor, di: torch.Tensor) -> tuple[torch.Tensor, None]:
        if ctx.in_cbf16:
            return torch.stack((dr, di), dim=-1).to(torch.bfloat16), None
        return torch.complex(dr.float(), di.float()).to(ctx.in_dtype), None


class _Combine4MFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        p_rr: torch.Tensor,
        p_ii: torch.Tensor,
        p_ri: torch.Tensor,
        p_ir: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        cbf16_out: bool,
        bias_reduce_dims: tuple[int, ...] | None,
    ) -> torch.Tensor:
        ctx.has_bias = bias is not None
        ctx.r_dtype = p_rr.dtype
        ctx.bias_reduce_dims = bias_reduce_dims
        bias_arg = _reshape_bias_for_reduce_dims(bias, p_rr.ndim, cbf16_out, bias_reduce_dims)
        return combine_4m(p_rr, p_ii, p_ri, p_ir, out_dtype, bias=bias_arg, cbf16_out=cbf16_out)

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        gr, gi = split_to_planar(grad_out, ctx.r_dtype)
        drr = gr if ctx.needs_input_grad[0] else None
        dii = -gr if ctx.needs_input_grad[1] else None
        dri = gi if ctx.needs_input_grad[2] else None
        dir_ = gi if ctx.needs_input_grad[3] else None
        db = None
        if ctx.has_bias and ctx.needs_input_grad[4]:
            goc = _ensure_complex_contiguous(grad_out, "grad_out")
            db = goc.sum(dim=ctx.bias_reduce_dims) if ctx.bias_reduce_dims else goc.clone()
        return drr, dii, dri, dir_, db, None, None, None


class _SplitGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().split_gelu_fwd(_cap(zc, ds), _cap(out, ds), sp)
        ctx.save_for_backward(zc)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (zc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gz = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().split_gelu_bwd(_cap(gc, ds), _cap(zc, ds), _cap(gz, ds), sp)
        return gz


class _ModUnaryEpsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, op: str, eps: float) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        native = load_native()
        if op == "mod_tanh":
            native.mod_tanh_fwd(_cap(zc, ds), _cap(out, ds), sp)
        else:
            native.mod_silu_fwd(_cap(zc, ds), _cap(out, ds), float(eps), sp)
        ctx.save_for_backward(zc)
        ctx.op = op
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (zc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gz = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        native = load_native()
        if ctx.op == "mod_tanh":
            native.mod_tanh_bwd(_cap(gc, ds), _cap(zc, ds), _cap(gz, ds), sp)
        else:
            native.mod_silu_bwd(_cap(gc, ds), _cap(zc, ds), _cap(gz, ds), ctx.eps, sp)
        return gz, None, None


class _ModSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, val: torch.Tensor, eps: float) -> torch.Tensor:
        gc = _ensure_complex_contiguous(gate, "gate")
        vc = _ensure_complex_contiguous(val, "val")
        out = torch.empty_like(gc)
        sp, ds = _current_stream_info(gc.device)
        load_native().mod_swiglu_fwd(_cap(gc, ds), _cap(vc, ds), _cap(out, ds), float(eps), sp)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(gc, vc)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        gc_s, vc_s = ctx.saved_tensors
        go = _ensure_complex_contiguous(grad_out, "grad_out")
        gg = torch.empty_like(gc_s) if ctx.needs_input_grad[0] else None
        gv = torch.empty_like(vc_s) if ctx.needs_input_grad[1] else None
        sp, ds = _current_stream_info(go.device)
        load_native().mod_swiglu_bwd(
            _cap(go, ds), _cap(gc_s, ds), _cap(vc_s, ds), _cap(gg, ds), _cap(gv, ds), ctx.eps, sp
        )
        return gg, gv, None


class _ComplexDropoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, p: float, seed: int, chan_stride: int) -> torch.Tensor:
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().dropout_fwd(_cap(zc, ds), _cap(out, ds), float(p), int(seed), int(chan_stride), sp)
        ctx.p = float(p)
        ctx.seed = int(seed)
        ctx.chan_stride = int(chan_stride)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gz = torch.empty_like(gc)
        sp, ds = _current_stream_info(gc.device)
        load_native().dropout_bwd(_cap(gc, ds), _cap(gz, ds), ctx.p, ctx.seed, ctx.chan_stride, sp)
        return gz, None, None, None


class _ComplexSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, dim: int, tau: float, phase_preserve: bool, eps: float) -> torch.Tensor:
        is_b = is_cbf16(z)
        l_ndim = z.ndim - (1 if is_b else 0)
        last_logical = l_ndim - 1
        dim_pos = dim if dim >= 0 else (l_ndim + dim)
        dim_was_last = (dim_pos == last_logical)
        zm = z.contiguous() if dim_was_last else z.movedim(dim_pos, last_logical).contiguous()
        lshape = _logical_shape(zm)
        out = torch.empty_like(zm) if phase_preserve else torch.empty(lshape, dtype=torch.float32, device=zm.device)
        sp, ds = _current_stream_info(zm.device)
        load_native().softmax_fwd(_cap(zm, ds), _cap(out, ds), float(tau), int(bool(phase_preserve)), float(eps), sp)
        ctx.save_for_backward(zm, out)
        ctx.dim_pos = dim_pos
        ctx.last_logical = last_logical
        ctx.dim_was_last = dim_was_last
        ctx.tau = float(tau)
        ctx.phase_preserve = bool(phase_preserve)
        ctx.eps = float(eps)
        return out if dim_was_last else out.movedim(last_logical, dim_pos)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        zm, fwd_out = ctx.saved_tensors
        if ctx.dim_was_last:
            gm = grad_out.contiguous()
        else:
            gm = grad_out.movedim(ctx.dim_pos, ctx.last_logical).contiguous()
        gz = torch.empty_like(zm)
        sp, ds = _current_stream_info(zm.device)
        load_native().softmax_bwd(
            _cap(gm, ds), _cap(zm, ds), _cap(fwd_out, ds), _cap(gz, ds),
            ctx.tau, int(ctx.phase_preserve), ctx.eps, sp,
        )
        return (gz if ctx.dim_was_last else gz.movedim(ctx.last_logical, ctx.dim_pos)), None, None, None, None


class _ModMaxPool2dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, kH: int, kW: int, sH: int, sW: int, pH: int, pW: int
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        lshape = _logical_shape(xc)
        N, C, H, W = lshape
        Ho = (H + 2 * pH - kH) // sH + 1
        Wo = (W + 2 * pW - kW) // sW + 1
        out = torch.empty((N, C, Ho, Wo, 2), dtype=torch.bfloat16, device=xc.device) if is_cbf16(xc) else torch.empty((N, C, Ho, Wo), dtype=xc.dtype, device=xc.device)
        idx = torch.empty((N, C, Ho, Wo), dtype=torch.int32, device=xc.device)
        sp, ds = _current_stream_info(xc.device)
        load_native().mod_maxpool2d_fwd(_cap(xc, ds), _cap(out, ds), _cap(idx, ds), kH, kW, sH, sW, pH, pW, sp)
        ctx.save_for_backward(idx)
        ctx.in_shape = xc.shape
        ctx.in_dtype = xc.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        (idx,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gi = torch.empty(ctx.in_shape, dtype=ctx.in_dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().mod_maxpool2d_bwd(_cap(gc, ds), _cap(idx, ds), _cap(gi, ds), sp)
        return gi, None, None, None, None, None, None


class _ComplexAvgPool2dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, kH: int, kW: int, sH: int, sW: int, pH: int, pW: int, count_include_pad: bool
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        lshape = _logical_shape(xc)
        N, C, H, W = lshape
        Ho = (H + 2 * pH - kH) // sH + 1
        Wo = (W + 2 * pW - kW) // sW + 1
        out = torch.empty((N, C, Ho, Wo, 2), dtype=torch.bfloat16, device=xc.device) if is_cbf16(xc) else torch.empty((N, C, Ho, Wo), dtype=xc.dtype, device=xc.device)
        sp, ds = _current_stream_info(xc.device)
        load_native().avgpool2d_fwd(_cap(xc, ds), _cap(out, ds), kH, kW, sH, sW, pH, pW, int(bool(count_include_pad)), sp)
        ctx.params = (kH, kW, sH, sW, pH, pW, int(bool(count_include_pad)))
        ctx.in_shape = xc.shape
        ctx.in_dtype = xc.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None, None, None]:
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        gi = torch.empty(ctx.in_shape, dtype=ctx.in_dtype, device=gc.device)
        sp, ds = _current_stream_info(gc.device)
        load_native().avgpool2d_bwd(_cap(gc, ds), _cap(gi, ds), *ctx.params, sp)
        return gi, None, None, None, None, None, None, None


class _ComplexBatchNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        gamma: torch.Tensor | None,
        beta: torch.Tensor | None,
        running_mean: torch.Tensor | None,
        running_cov: torch.Tensor | None,
        training: bool,
        momentum: float,
        eps: float,
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        lshape = _logical_shape(xc)
        C = lshape[1]
        out = torch.empty_like(xc)
        need_bwd = any(ctx.needs_input_grad[:3])
        save_m = torch.empty(C, dtype=torch.complex64, device=xc.device) if need_bwd else None
        save_w = torch.empty((C, 3), dtype=torch.float32, device=xc.device) if need_bwd else None
        gc = gamma.contiguous() if gamma is not None else None
        bc = beta.contiguous() if beta is not None else None
        rm = running_mean.contiguous() if running_mean is not None else None
        rc = running_cov.contiguous() if running_cov is not None else None
        sp, ds = _current_stream_info(xc.device)
        load_native().batch_norm_fwd(
            _cap(xc, ds), _cap(gc, ds), _cap(bc, ds), _cap(out, ds),
            _cap(rm, ds), _cap(rc, ds), _cap(save_m, ds), _cap(save_w, ds),
            int(bool(training)), float(momentum), float(eps), sp,
        )
        if need_bwd:
            ctx.save_for_backward(xc, save_m, save_w, gc)
        ctx.has_gamma = gamma is not None
        ctx.has_beta = beta is not None
        ctx.C = C
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None, None, None]:
        xc, save_m, save_w, gc = ctx.saved_tensors
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        gx = torch.empty_like(xc)
        gg = torch.empty((ctx.C, 3), dtype=torch.float32, device=xc.device) if (ctx.has_gamma and ctx.needs_input_grad[1]) else None
        if ctx.has_beta and ctx.needs_input_grad[2]:
            gb = torch.empty((ctx.C, 2), dtype=torch.bfloat16, device=xc.device) if is_cbf16(xc) else torch.empty(ctx.C, dtype=xc.dtype, device=xc.device)
        else:
            gb = None
        sp, ds = _current_stream_info(xc.device)
        load_native().batch_norm_bwd(
            _cap(goc, ds), _cap(xc, ds), _cap(save_m, ds), _cap(save_w, ds), _cap(gc, ds),
            _cap(gx, ds), _cap(gg, ds), _cap(gb, ds), sp,
        )
        return (gx if ctx.needs_input_grad[0] else None), gg, gb, None, None, None, None, None


class _ComplexGroupNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        num_groups: int,
        gamma: torch.Tensor | None,
        beta: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        lshape = _logical_shape(xc)
        N, C = lshape[0], lshape[1]
        G = int(num_groups)
        out = torch.empty_like(xc)
        need_bwd = any(ctx.needs_input_grad[:4])
        save_m = torch.empty(N * G, dtype=torch.complex64, device=xc.device) if need_bwd else None
        save_w = torch.empty((N * G, 3), dtype=torch.float32, device=xc.device) if need_bwd else None
        gc = gamma.contiguous() if gamma is not None else None
        bc = beta.contiguous() if beta is not None else None
        sp, ds = _current_stream_info(xc.device)
        load_native().group_norm_fwd(
            _cap(xc, ds), _cap(gc, ds), _cap(bc, ds), _cap(out, ds), _cap(save_m, ds), _cap(save_w, ds),
            G, float(eps), sp,
        )
        if need_bwd:
            ctx.save_for_backward(xc, save_m, save_w, gc)
        ctx.num_groups = G
        ctx.C = C
        ctx.has_gamma = gamma is not None
        ctx.has_beta = beta is not None
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, torch.Tensor | None, torch.Tensor | None, None]:
        xc, save_m, save_w, gc = ctx.saved_tensors
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        gx = torch.empty_like(xc)
        gg = torch.empty((ctx.C, 3), dtype=torch.float32, device=xc.device) if (ctx.has_gamma and ctx.needs_input_grad[2]) else None
        if ctx.has_beta and ctx.needs_input_grad[3]:
            gb = torch.empty((ctx.C, 2), dtype=torch.bfloat16, device=xc.device) if is_cbf16(xc) else torch.empty(ctx.C, dtype=xc.dtype, device=xc.device)
        else:
            gb = None
        sp, ds = _current_stream_info(xc.device)
        load_native().group_norm_bwd(
            _cap(goc, ds), _cap(xc, ds), _cap(save_m, ds), _cap(save_w, ds), _cap(gc, ds),
            _cap(gx, ds), _cap(gg, ds), _cap(gb, ds), ctx.num_groups, sp,
        )
        return (gx if ctx.needs_input_grad[0] else None), None, gg, gb, None


def split_gelu(z: torch.Tensor) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.split_gelu(z)
    return _SplitGeluFn.apply(z)


def mod_silu(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.mod_silu(z, eps=eps)
    return _ModUnaryEpsFn.apply(z, "mod_silu", eps)


def mod_tanh(z: torch.Tensor) -> torch.Tensor:
    if not use_cuda_native(z):
        return _cpu.mod_tanh(z)
    return _ModUnaryEpsFn.apply(z, "mod_tanh", 0.0)


def mod_swiglu(gate: torch.Tensor, val: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if not use_cuda_native(gate):
        return _cpu.mod_swiglu(gate, val, eps=eps)
    return _ModSwiGLUFn.apply(gate, val, eps)


def complex_dropout(z: torch.Tensor, p: float = 0.5, training: bool = True, seed: int | None = None) -> torch.Tensor:
    if not training or p == 0.0:
        return z
    if not use_cuda_native(z):
        return _cpu.complex_dropout(z, p=p, training=training, seed=seed, channel_2d=False)
    s = int(torch.randint(0, 2**31 - 1, (1,)).item()) if seed is None else int(seed)
    return _ComplexDropoutFn.apply(z, float(p), s, 1)


def complex_dropout2d(z: torch.Tensor, p: float = 0.5, training: bool = True, seed: int | None = None) -> torch.Tensor:
    if not training or p == 0.0:
        return z
    lshape = _logical_shape(z)
    if len(lshape) < 3:
        raise ValueError("complex_dropout2d expects [N, C, H, ...] tensor")
    if not use_cuda_native(z):
        return _cpu.complex_dropout(z, p=p, training=training, seed=seed, channel_2d=True)
    spatial = 1
    for d in lshape[2:]:
        spatial *= d
    s = int(torch.randint(0, 2**31 - 1, (1,)).item()) if seed is None else int(seed)
    return _ComplexDropoutFn.apply(z, float(p), s, max(spatial, 1))


def complex_softmax(
    z: torch.Tensor, dim: int = -1, tau: float = 1.0, phase_preserve: bool = True, eps: float = 1e-12
) -> torch.Tensor:
    """Complex modulus softmax along `dim`; outputs phase-preserving complex or real f32 probs."""
    if not use_cuda_native(z):
        return _cpu.complex_softmax(z, dim=dim, tau=tau, phase_preserve=phase_preserve, eps=eps)
    return _ComplexSoftmaxFn.apply(z, dim, tau, phase_preserve, eps)


def mod_max_pool2d(
    x: torch.Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> torch.Tensor:
    kH, kW = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    s = kernel_size if stride is None else stride
    sH, sW = (s, s) if isinstance(s, int) else s
    pH, pW = (padding, padding) if isinstance(padding, int) else padding
    if not use_cuda_native(x):
        return _cpu.mod_max_pool2d(x, kH, kW, sH, sW, pH, pW)
    return _ModMaxPool2dFn.apply(x, kH, kW, sH, sW, pH, pW)


def complex_avg_pool2d(
    x: torch.Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
    count_include_pad: bool = True,
) -> torch.Tensor:
    kH, kW = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    s = kernel_size if stride is None else stride
    sH, sW = (s, s) if isinstance(s, int) else s
    pH, pW = (padding, padding) if isinstance(padding, int) else padding
    if not use_cuda_native(x):
        return _cpu.complex_avg_pool2d(x, kH, kW, sH, sW, pH, pW, count_include_pad)
    return _ComplexAvgPool2dFn.apply(x, kH, kW, sH, sW, pH, pW, count_include_pad)


def complex_adaptive_avg_pool2d(x: torch.Tensor, output_size: int | tuple[int, int]) -> torch.Tensor:
    oh, ow = (output_size, output_size) if isinstance(output_size, int) else output_size
    lshape = _logical_shape(x)
    H, W = lshape[-2], lshape[-1]
    if oh == 1 and ow == 1:
        dim_pair = (-3, -2) if is_cbf16(x) else (-2, -1)
        return x.mean(dim=dim_pair, keepdim=True)
    if H % oh == 0 and W % ow == 0:
        sH, sW = H // oh, W // ow
        return complex_avg_pool2d(x, (sH, sW), (sH, sW), (0, 0), True)
    raw = x.contiguous() if is_cbf16(x) else torch.view_as_real(x.resolve_conj())
    xr = raw.permute(0, 1, 4, 2, 3).reshape(lshape[0], lshape[1] * 2, H, W)
    yr = torch.nn.functional.adaptive_avg_pool2d(xr, (oh, ow)).reshape(lshape[0], lshape[1], 2, oh, ow).permute(0, 1, 3, 4, 2).contiguous()
    return yr.to(torch.bfloat16) if is_cbf16(x) else torch.view_as_complex(yr).to(x.dtype)


def complex_batch_norm(
    x: torch.Tensor,
    running_mean: torch.Tensor | None = None,
    running_cov: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> torch.Tensor:
    if not use_cuda_native(x) or x.dtype == torch.cdouble:
        return _cpu.complex_batch_norm(x, running_mean, running_cov, weight, bias, training=training, momentum=momentum, eps=eps)
    return _ComplexBatchNormFn.apply(x, weight, bias, running_mean, running_cov, training, momentum, eps)


def complex_group_norm(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if not use_cuda_native(x) or x.dtype == torch.cdouble:
        return _cpu.complex_group_norm(x, num_groups, weight, bias, eps=eps)
    return _ComplexGroupNormFn.apply(x, num_groups, weight, bias, eps)


def complex_instance_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    C = _logical_shape(x)[1]
    return complex_group_norm(x, C, weight=weight, bias=bias, eps=eps)


def cayley_unitary(skew_matrix: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute exact unitary matrix U = (I - A)(I + A)^{-1} from skew-Hermitian A = 0.5*(M - M^H)."""
    A = 0.5 * (skew_matrix - skew_matrix.conj().transpose(-2, -1))
    n = A.shape[-1]
    I = torch.eye(n, dtype=A.dtype, device=A.device) * (1.0 + eps)
    return torch.linalg.solve(I + A, I - A)


class _ComplexDepthwiseConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        stride: int,
        padding: int,
        dilation: int,
    ) -> torch.Tensor:
        xc = _ensure_complex_contiguous(x, "x")
        wc = _ensure_complex_contiguous(weight, "weight")
        bc = _ensure_complex_contiguous(bias, "bias") if bias is not None else None
        lshape = _logical_shape(xc)
        wshape = _logical_shape(wc)
        B, C, L_in = lshape
        K = wshape[2]
        L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) // stride + 1
        if is_cbf16(xc):
            out = torch.empty((B, C, L_out, 2), dtype=torch.bfloat16, device=xc.device)
        else:
            out = torch.empty((B, C, L_out), dtype=xc.dtype, device=xc.device)
        sp, ds = _current_stream_info(xc.device)
        load_native().depthwise_conv1d_fwd(
            _cap(xc, ds), _cap(wc, ds), _cap(bc, ds), _cap(out, ds),
            int(stride), int(padding), int(dilation), sp,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(xc, wc)
        ctx.has_bias = bias is not None
        ctx.params = (int(stride), int(padding), int(dilation))
        ctx.bias_shape = tuple(bias.shape) if bias is not None else None
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        xc, wc = ctx.saved_tensors
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        gx = torch.empty_like(xc) if ctx.needs_input_grad[0] else None
        gw = torch.empty_like(wc) if ctx.needs_input_grad[1] else None
        gb = torch.empty(ctx.bias_shape, dtype=xc.dtype, device=xc.device) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        stride, padding, dilation = ctx.params
        sp, ds = _current_stream_info(xc.device)
        load_native().depthwise_conv1d_bwd(
            _cap(goc, ds), _cap(xc, ds), _cap(wc, ds),
            _cap(gx, ds), _cap(gw, ds), _cap(gb, ds),
            stride, padding, dilation, sp,
        )
        return gx, gw, gb, None, None, None


def complex_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    precision: str = "auto",
) -> torch.Tensor:
    p = precision.lower()
    # Fused CUDA depthwise complex conv1d avoids PyTorch's slow non-cuDNN grouped complex64 fallback
    if p in ("native", "auto") and use_cuda_native(x) and groups > 1:
        lshape = _logical_shape(x)
        wshape = _logical_shape(weight)
        if (
            len(lshape) == 3
            and len(wshape) == 3
            and lshape[1] == groups
            and wshape[0] == groups
            and wshape[1] == 1
            and x.dtype == weight.dtype
            and (bias is None or bias.dtype == x.dtype)
        ):
            return _ComplexDepthwiseConv1dFn.apply(x, weight, bias, int(stride), int(padding), int(dilation))
    if p in ("native", "auto") and not is_cbf16(x) and x.dtype != torch.complex32:
        return torch.nn.functional.conv1d(x, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    mode_3m = p.startswith("3m_")
    rd_name = p.replace("3m_", "").replace("4m_", "")
    if p == "auto":
        rd = torch.float16 if x.dtype == torch.complex32 else torch.bfloat16
        mode_3m = True
    else:
        rd = {"fp16": torch.float16, "f16": torch.float16, "bf16": torch.bfloat16, "tf32": torch.float32, "f32": torch.float32}[rd_name]
    b_dims = (0, 2) if not is_cbf16(x) else (0, 2)
    if mode_3m:
        xr, xi, xs = _Split3MFn.apply(x, rd)
        wr, wi, ws = _Split3MFn.apply(weight, rd)
        p1 = torch.nn.functional.conv1d(xr, wr, stride=stride, padding=padding, dilation=dilation, groups=groups)
        p2 = torch.nn.functional.conv1d(xi, wi, stride=stride, padding=padding, dilation=dilation, groups=groups)
        p3 = torch.nn.functional.conv1d(xs, ws, stride=stride, padding=padding, dilation=dilation, groups=groups)
        return _Combine3MFn.apply(p1, p2, p3, bias, x.dtype, is_cbf16(x), b_dims)
    xr, xi = _Split2MFn.apply(x, rd)
    wr, wi = _Split2MFn.apply(weight, rd)
    p_rr = torch.nn.functional.conv1d(xr, wr, stride=stride, padding=padding, dilation=dilation, groups=groups)
    p_ii = torch.nn.functional.conv1d(xi, wi, stride=stride, padding=padding, dilation=dilation, groups=groups)
    p_ri = torch.nn.functional.conv1d(xr, wi, stride=stride, padding=padding, dilation=dilation, groups=groups)
    p_ir = torch.nn.functional.conv1d(xi, wr, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return _Combine4MFn.apply(p_rr, p_ii, p_ri, p_ir, bias, x.dtype, is_cbf16(x), b_dims)


def complex_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
    precision: str = "auto",
) -> torch.Tensor:
    p = precision.lower()
    if p in ("native", "auto") and not is_cbf16(x) and x.dtype != torch.complex32:
        return torch.nn.functional.conv2d(x, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    mode_3m = p.startswith("3m_")
    rd_name = p.replace("3m_", "").replace("4m_", "")
    if p == "auto":
        rd = torch.float16 if x.dtype == torch.complex32 else torch.bfloat16
        mode_3m = True
    else:
        rd = {"fp16": torch.float16, "f16": torch.float16, "bf16": torch.bfloat16, "tf32": torch.float32, "f32": torch.float32}[rd_name]
    b_dims = (0, 2, 3)
    if mode_3m:
        xr, xi, xs = _Split3MFn.apply(x, rd)
        wr, wi, ws = _Split3MFn.apply(weight, rd)
        p1 = torch.nn.functional.conv2d(xr, wr, stride=stride, padding=padding, dilation=dilation, groups=groups)
        p2 = torch.nn.functional.conv2d(xi, wi, stride=stride, padding=padding, dilation=dilation, groups=groups)
        p3 = torch.nn.functional.conv2d(xs, ws, stride=stride, padding=padding, dilation=dilation, groups=groups)
        return _Combine3MFn.apply(p1, p2, p3, bias, x.dtype, is_cbf16(x), b_dims)
    xr, xi = _Split2MFn.apply(x, rd)
    wr, wi = _Split2MFn.apply(weight, rd)
    p_rr = torch.nn.functional.conv2d(xr, wr, stride=stride, padding=padding, dilation=dilation, groups=groups)
    p_ii = torch.nn.functional.conv2d(xi, wi, stride=stride, padding=padding, dilation=dilation, groups=groups)
    p_ri = torch.nn.functional.conv2d(xr, wi, stride=stride, padding=padding, dilation=dilation, groups=groups)
    p_ir = torch.nn.functional.conv2d(xi, wr, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return _Combine4MFn.apply(p_rr, p_ii, p_ri, p_ir, bias, x.dtype, is_cbf16(x), b_dims)


def complex_conv_transpose2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    output_padding: int | tuple[int, int] = 0,
    groups: int = 1,
    dilation: int | tuple[int, int] = 1,
    precision: str = "auto",
) -> torch.Tensor:
    p = precision.lower()
    if p in ("native", "auto") and not is_cbf16(x) and x.dtype != torch.complex32:
        return torch.nn.functional.conv_transpose2d(
            x, weight, bias, stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation
        )
    mode_3m = p.startswith("3m_")
    rd_name = p.replace("3m_", "").replace("4m_", "")
    if p == "auto":
        rd = torch.float16 if x.dtype == torch.complex32 else torch.bfloat16
        mode_3m = True
    else:
        rd = {"fp16": torch.float16, "f16": torch.float16, "bf16": torch.bfloat16, "tf32": torch.float32, "f32": torch.float32}[rd_name]
    b_dims = (0, 2, 3)
    kw = dict(stride=stride, padding=padding, output_padding=output_padding, groups=groups, dilation=dilation)
    if mode_3m:
        xr, xi, xs = _Split3MFn.apply(x, rd)
        wr, wi, ws = _Split3MFn.apply(weight, rd)
        p1 = torch.nn.functional.conv_transpose2d(xr, wr, **kw)
        p2 = torch.nn.functional.conv_transpose2d(xi, wi, **kw)
        p3 = torch.nn.functional.conv_transpose2d(xs, ws, **kw)
        return _Combine3MFn.apply(p1, p2, p3, bias, x.dtype, is_cbf16(x), b_dims)
    xr, xi = _Split2MFn.apply(x, rd)
    wr, wi = _Split2MFn.apply(weight, rd)
    p_rr = torch.nn.functional.conv_transpose2d(xr, wr, **kw)
    p_ii = torch.nn.functional.conv_transpose2d(xi, wi, **kw)
    p_ri = torch.nn.functional.conv_transpose2d(xr, wi, **kw)
    p_ir = torch.nn.functional.conv_transpose2d(xi, wr, **kw)
    return _Combine4MFn.apply(p_rr, p_ii, p_ri, p_ir, bias, x.dtype, is_cbf16(x), b_dims)


def ozaki_fp64_matmul(A: torch.Tensor, B: torch.Tensor, beta: int = 53) -> torch.Tensor:
    """Exact-FP64-accuracy real matrix multiply ``A @ B`` via Ozaki Scheme II CRT on INT8 Tensor Cores.

    Decomposes FP64 inputs into 16 pairwise-coprime 8-bit modular residues (product ~2^125.2),
    executes 16 exact INT8->INT32 Tensor Core GEMMs via ``torch._int_mm``, and reconstructs
    exact FP64 outputs in a fused double-double CUDA kernel. Automatically falls back to
    ``torch.matmul`` on CPU or for unsupported shapes (``K > 16384`` or small matrices).
    """
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"ozaki_fp64_matmul expects 2D [M,K] @ [K,N], got {tuple(A.shape)} @ {tuple(B.shape)}")
    M, K = A.shape
    N = B.shape[1]
    if (
        not use_cuda_native(A)
        or not hasattr(torch, "_int_mm")
        or K > 16384
        or M < 32
        or N < 32
        or K < 16
    ):
        return torch.matmul(A.to(torch.float64), B.to(torch.float64))

    A64 = A.to(torch.float64).contiguous()
    B64 = B.to(torch.float64).contiguous()

    # cuBLASLt INT8 Tensor Core matmul via torch._int_mm requires 32-element aligned dims on sm_86
    Mp = ((M + 31) // 32) * 32
    Kp = ((K + 31) // 32) * 32
    Np = ((N + 31) // 32) * 32
    if Mp != M or Kp != K:
        Ap = torch.zeros((Mp, Kp), dtype=torch.float64, device=A.device)
        Ap[:M, :K] = A64
        A64 = Ap
    if Kp != K or Np != N:
        Bp = torch.zeros((Kp, Np), dtype=torch.float64, device=B.device)
        Bp[:K, :N] = B64
        B64 = Bp

    row_max = A64.abs().amax(dim=1)
    col_max = B64.abs().amax(dim=0)
    ea = torch.where(row_max > 0.0, torch.ceil(torch.log2(row_max.clamp_min(1e-300))), torch.zeros_like(row_max)).to(torch.int32).contiguous()
    eb = torch.where(col_max > 0.0, torch.ceil(torch.log2(col_max.clamp_min(1e-300))), torch.zeros_like(col_max)).to(torch.int32).contiguous()

    a_mod = torch.empty((16, Mp, Kp), dtype=torch.int8, device=A.device)
    b_mod = torch.empty((16, Kp, Np), dtype=torch.int8, device=B.device)
    prod_mod = torch.empty((16, Mp, Np), dtype=torch.int32, device=A.device)
    out = torch.empty((Mp, Np), dtype=torch.float64, device=A.device)

    sp, ds = _current_stream_info(A.device)
    native = load_native()
    native.ozaki_mod_encode(_cap(A64, ds), _cap(ea, ds), _cap(a_mod, ds), 0, int(beta), sp)
    native.ozaki_mod_encode(_cap(B64, ds), _cap(eb, ds), _cap(b_mod, ds), 1, int(beta), sp)
    for s in range(16):
        prod_mod[s] = torch._int_mm(a_mod[s], b_mod[s])
    native.ozaki_crt_decode(_cap(prod_mod, ds), _cap(ea, ds), _cap(eb, ds), _cap(out, ds), int(beta), sp)
    return out[:M, :N] if (Mp != M or Np != N) else out


def _ozaki_complex_3m_mm(
    xr: torch.Tensor, xi: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss 3M complex matmul (xr + i*xi) @ (wr + i*wi) in FP64 via Ozaki Scheme II INT8 TC."""
    p1 = ozaki_fp64_matmul(xr, wr)
    p2 = ozaki_fp64_matmul(xi, wi)
    p3 = ozaki_fp64_matmul(xr + xi, wr + wi)
    return p1 - p2, p3 - p1 - p2


class _ComplexOzakiFp64LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        orig_dtype = x.dtype
        lead = x.shape[:-1]
        in_f = x.shape[-1]
        out_f = weight.shape[0]
        x2 = x.reshape(-1, in_f).to(torch.complex128)
        w2 = weight.to(torch.complex128)
        xr, xi = x2.real.contiguous(), x2.imag.contiguous()
        wrt, wit = w2.real.t().contiguous(), w2.imag.t().contiguous()
        yr, yi = _ozaki_complex_3m_mm(xr, xi, wrt, wit)
        out = torch.complex(yr, yi).reshape(*lead, out_f)
        if bias is not None:
            out = out + bias.to(torch.complex128)
        ctx.save_for_backward(xr, xi, w2.real.contiguous(), w2.imag.contiguous())
        ctx.has_bias = bias is not None
        ctx.orig_dtype = orig_dtype
        ctx.x_shape = x.shape
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        xr, xi, wr, wi = ctx.saved_tensors
        go = grad_out.reshape(-1, grad_out.shape[-1]).to(torch.complex128)
        gor, goi = go.real.contiguous(), go.imag.contiguous()
        gx = gw = gb = None
        if ctx.needs_input_grad[0]:
            # grad_x = grad_out @ conj(weight)
            gxr, gxi = _ozaki_complex_3m_mm(gor, goi, wr, -wi)
            gx = torch.complex(gxr, gxi).reshape(ctx.x_shape).to(ctx.orig_dtype)
        if ctx.needs_input_grad[1]:
            # grad_weight = grad_out^T @ conj(x)
            gwr, gwi = _ozaki_complex_3m_mm(gor.t().contiguous(), goi.t().contiguous(), xr, -xi)
            gw = torch.complex(gwr, gwi).to(ctx.orig_dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = go.sum(dim=0).to(ctx.orig_dtype)
        return gx, gw, gb


def complex_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    precision: str = "auto",
) -> torch.Tensor:
    """Complex linear transform x @ weight^T + bias.

    precision:
      - 'auto': 4M fp16 for chalf, 4M bf16 (or fp16 on sm_75) for cbf16, native cuBLAS/CPU F.linear for cfloat/cdouble
      - 'fp16'|'fp16_fast'|'bf16'|'tf32'|'f32': 4M Tensor-Core / real-GEMM path
      - '3m_fp16'|'3m_fp16_fast'|'3m_bf16'|'3m_tf32'|'3m_f32': Gauss 3-GEMM path (~25% fewer GEMMs;
        '3m_f32' enforces IEEE FP32 accumulation with allow_tf32=False; '3m_fp16_fast' enables FP16 accumulate)
      - 'ozaki_fp64': Ozaki Scheme II (CRT) INT8 Tensor Core Gauss-3M path for full FP64 ``complex128`` accuracy
      - 'native': PyTorch native F.linear (cfloat/cdouble only)
    """
    p = precision.lower()
    if p in ("ozaki_fp64", "3m_ozaki_fp64"):
        if is_cbf16(x) or x.dtype == torch.complex32:
            raise TypeError(f"ozaki_fp64 expects complex64 or complex128, got {x.dtype}")
        return _ComplexOzakiFp64LinearFn.apply(x, weight, bias)
    if p == "native":
        if is_cbf16(x) or x.dtype == torch.complex32:
            raise TypeError(f"PyTorch native F.linear does not support {x.dtype}; use precision='auto'|'fp16'|'bf16'")
        return torch.nn.functional.linear(x, weight, bias)
    if p == "auto":
        if not x.is_cuda:
            if not is_cbf16(x) and x.dtype != torch.complex32:
                return torch.nn.functional.linear(x, weight, bias)
            xr, xi = _cpu.split_to_planar(x, torch.float32)
            wr, wi = _cpu.split_to_planar(weight, torch.float32)
            wt_r, wt_i = wr.t(), wi.t()
            return _cpu.combine_4m(
                torch.matmul(xr, wt_r), torch.matmul(xi, wt_i),
                torch.matmul(xr, wt_i), torch.matmul(xi, wt_r),
                x.dtype, bias=bias, cbf16_out=is_cbf16(x),
            )
        if x.dtype == torch.complex32:
            return _Complex4MLinearFn.apply(x, weight, bias, torch.float16)
        if is_cbf16(x):
            rd = torch.bfloat16 if supports_bf16_tensor_cores(x.device) else torch.float16
            return _Complex4MLinearFn.apply(x, weight, bias, rd)
        return torch.nn.functional.linear(x, weight, bias)

    if not use_cuda_native(x):
        xr, xi = _cpu.split_to_planar(x, torch.float32)
        wr, wi = _cpu.split_to_planar(weight, torch.float32)
        if p.startswith("3m_"):
            p1 = torch.matmul(xr, wr.t())
            p2 = torch.matmul(xi, wi.t())
            p3 = torch.matmul(xr + xi, (wr + wi).t())
            return _cpu.combine_3m(p1, p2, p3, x.dtype, bias=bias, cbf16_out=is_cbf16(x))
        wt_r, wt_i = wr.t(), wi.t()
        return _cpu.combine_4m(
            torch.matmul(xr, wt_r), torch.matmul(xi, wt_i),
            torch.matmul(xr, wt_i), torch.matmul(xi, wt_r),
            x.dtype, bias=bias, cbf16_out=is_cbf16(x),
        )

    dtype_map = {
        "fp16": torch.float16,
        "f16": torch.float16,
        "fp16_fast": torch.float16,
        "bf16": torch.bfloat16,
        "tf32": torch.float32,
        "f32": torch.float32,
    }
    mode_3m = p.startswith("3m_")
    sub = p[3:] if mode_3m else p
    if sub not in dtype_map:
        raise ValueError(f"Unknown precision {precision!r}")
    rd = dtype_map[sub]
    if rd == torch.bfloat16 and not supports_bf16_tensor_cores(x.device):
        rd = torch.float16
    allow_tf32 = True if sub == "tf32" else (False if sub == "f32" else None)
    fp16_red = True if sub == "fp16_fast" else (False if sub in ("fp16", "f16") else None)

    with _matmul_precision_scope(allow_tf32=allow_tf32, fp16_reduced=fp16_red):
        if mode_3m:
            xr, xi, xs = _Split3MFn.apply(x, rd)
            wr, wi, ws = _Split3MFn.apply(weight, rd)
            p1 = torch.matmul(xr, wr.t())
            p2 = torch.matmul(xi, wi.t())
            p3 = torch.matmul(xs, ws.t())
            b_dims = tuple(range(x.ndim - (2 if is_cbf16(x) else 1))) or None
            return _Combine3MFn.apply(p1, p2, p3, bias, x.dtype, is_cbf16(x), b_dims)
        return _Complex4MLinearFn.apply(x, weight, bias, rd)
