"""PyTorch ``torch.library.custom_op`` registrations for ``cplx_torch``.

Registers core ``cplx_ops`` CUDA/CPU primitives under the ``cplx_torch::`` namespace
with ``register_fake`` (FakeTensor / meta shape inference) and ``register_autograd``
so mixed real+complex models can trace cleanly through ``torch.compile`` / ``torch.export``
without opaque Python graph breaks.
"""

from __future__ import annotations

import torch

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous

_REGISTERED = False


def register_custom_ops() -> None:
    """Register ``cplx_torch::*`` custom ops with ``torch.library`` (idempotent)."""
    global _REGISTERED
    if _REGISTERED or not hasattr(torch.library, "custom_op"):
        return
    _REGISTERED = True

    # ---- modrelu ----
    @torch.library.custom_op("cplx_torch::modrelu", mutates_args=())
    def _modrelu_op(z: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if not use_cuda_native(z):
            return _cpu.modrelu(z, bias, eps)
        zc = _ensure_complex_contiguous(z, "z")
        bc = bias.to(device=zc.device, dtype=torch.float32).contiguous()
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().modrelu_fwd(_cap(zc, ds), _cap(bc, ds), _cap(out, ds), float(eps), sp)
        return out

    @_modrelu_op.register_fake
    def _modrelu_fake(z: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return torch.empty_like(z)

    @torch.library.custom_op("cplx_torch::modrelu_bwd", mutates_args=())
    def _modrelu_bwd_op(
        grad_out: torch.Tensor, z: torch.Tensor, bias: torch.Tensor, eps: float, need_bias: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not use_cuda_native(z):
            with torch.enable_grad():
                zr = z.detach().requires_grad_(True)
                br = bias.detach().requires_grad_(need_bias)
                y = _cpu.modrelu(zr, br, eps)
                if need_bias:
                    gz, gb = torch.autograd.grad(y, (zr, br), grad_out)
                else:
                    (gz,) = torch.autograd.grad(y, (zr,), grad_out)
                    gb = torch.zeros_like(bias)
            return gz, gb
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        zc = _ensure_complex_contiguous(z, "z")
        bc = bias.to(device=zc.device, dtype=torch.float32).contiguous()
        gz = torch.empty_like(zc)
        gb = torch.zeros_like(bc)
        sp, ds = _current_stream_info(zc.device)
        load_native().modrelu_bwd(
            _cap(goc, ds), _cap(zc, ds), _cap(bc, ds), _cap(gz, ds),
            _cap(gb, ds) if need_bias else None, float(eps), sp,
        )
        return gz, gb

    @_modrelu_bwd_op.register_fake
    def _modrelu_bwd_fake(
        grad_out: torch.Tensor, z: torch.Tensor, bias: torch.Tensor, eps: float, need_bias: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(z), torch.empty_like(bias, dtype=torch.float32)

    def _modrelu_setup(ctx, inputs, output):
        z, bias, eps = inputs
        ctx.save_for_backward(z, bias)
        ctx.eps = float(eps)

    def _modrelu_backward(ctx, grad_out):
        z, bias = ctx.saved_tensors
        need_b = bool(ctx.needs_input_grad[1])
        gz, gb = torch.ops.cplx_torch.modrelu_bwd(grad_out, z, bias, ctx.eps, need_b)
        return (gz if ctx.needs_input_grad[0] else None), (gb.to(bias.dtype) if need_b else None), None

    _modrelu_op.register_autograd(_modrelu_backward, setup_context=_modrelu_setup)

    # ---- cardioid ----
    @torch.library.custom_op("cplx_torch::cardioid", mutates_args=())
    def _cardioid_op(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        if not use_cuda_native(z):
            return _cpu.cardioid(z, eps)
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().cardioid_fwd(_cap(zc, ds), _cap(out, ds), float(eps), sp)
        return out

    @_cardioid_op.register_fake
    def _cardioid_fake(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return torch.empty_like(z)

    @torch.library.custom_op("cplx_torch::cardioid_bwd", mutates_args=())
    def _cardioid_bwd_op(grad_out: torch.Tensor, z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        if not use_cuda_native(z):
            with torch.enable_grad():
                zr = z.detach().requires_grad_(True)
                y = _cpu.cardioid(zr, eps)
                (gz,) = torch.autograd.grad(y, (zr,), grad_out)
            return gz
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        zc = _ensure_complex_contiguous(z, "z")
        gz = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().cardioid_bwd(_cap(goc, ds), _cap(zc, ds), _cap(gz, ds), float(eps), sp)
        return gz

    @_cardioid_bwd_op.register_fake
    def _cardioid_bwd_fake(grad_out: torch.Tensor, z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return torch.empty_like(z)

    def _cardioid_setup(ctx, inputs, output):
        z, eps = inputs
        ctx.save_for_backward(z)
        ctx.eps = float(eps)

    def _cardioid_backward(ctx, grad_out):
        (z,) = ctx.saved_tensors
        return torch.ops.cplx_torch.cardioid_bwd(grad_out, z, ctx.eps), None

    _cardioid_op.register_autograd(_cardioid_backward, setup_context=_cardioid_setup)

    # ---- zrelu ----
    @torch.library.custom_op("cplx_torch::zrelu", mutates_args=())
    def _zrelu_op(z: torch.Tensor) -> torch.Tensor:
        if not use_cuda_native(z):
            return _cpu.zrelu(z)
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().zrelu_fwd(_cap(zc, ds), _cap(out, ds), sp)
        return out

    @_zrelu_op.register_fake
    def _zrelu_fake(z: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(z)

    @torch.library.custom_op("cplx_torch::zrelu_bwd", mutates_args=())
    def _zrelu_bwd_op(grad_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if not use_cuda_native(z):
            with torch.enable_grad():
                zr = z.detach().requires_grad_(True)
                y = _cpu.zrelu(zr)
                (gz,) = torch.autograd.grad(y, (zr,), grad_out)
            return gz
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        zc = _ensure_complex_contiguous(z, "z")
        gz = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().zrelu_bwd(_cap(goc, ds), _cap(zc, ds), _cap(gz, ds), sp)
        return gz

    @_zrelu_bwd_op.register_fake
    def _zrelu_bwd_fake(grad_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(z)

    def _zrelu_setup(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)

    def _zrelu_backward(ctx, grad_out):
        (z,) = ctx.saved_tensors
        return torch.ops.cplx_torch.zrelu_bwd(grad_out, z)

    _zrelu_op.register_autograd(_zrelu_backward, setup_context=_zrelu_setup)

    # ---- split_gelu ----
    @torch.library.custom_op("cplx_torch::split_gelu", mutates_args=())
    def _split_gelu_op(z: torch.Tensor) -> torch.Tensor:
        if not use_cuda_native(z):
            return _cpu.split_gelu(z)
        zc = _ensure_complex_contiguous(z, "z")
        out = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().split_gelu_fwd(_cap(zc, ds), _cap(out, ds), sp)
        return out

    @_split_gelu_op.register_fake
    def _split_gelu_fake(z: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(z)

    @torch.library.custom_op("cplx_torch::split_gelu_bwd", mutates_args=())
    def _split_gelu_bwd_op(grad_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if not use_cuda_native(z):
            with torch.enable_grad():
                zr = z.detach().requires_grad_(True)
                y = _cpu.split_gelu(zr)
                (gz,) = torch.autograd.grad(y, (zr,), grad_out)
            return gz
        goc = _ensure_complex_contiguous(grad_out, "grad_out")
        zc = _ensure_complex_contiguous(z, "z")
        gz = torch.empty_like(zc)
        sp, ds = _current_stream_info(zc.device)
        load_native().split_gelu_bwd(_cap(goc, ds), _cap(zc, ds), _cap(gz, ds), sp)
        return gz

    @_split_gelu_bwd_op.register_fake
    def _split_gelu_bwd_fake(grad_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(z)

    def _split_gelu_setup(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)

    def _split_gelu_backward(ctx, grad_out):
        (z,) = ctx.saved_tensors
        return torch.ops.cplx_torch.split_gelu_bwd(grad_out, z)

    _split_gelu_op.register_autograd(_split_gelu_backward, setup_context=_split_gelu_setup)

    # ---- fused SMEM 1D spectral filter ----
    @torch.library.custom_op("cplx_torch::spectral_filter_1d", mutates_args=())
    def _spectral_filter_1d_op(x: torch.Tensor, h_ft: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        if (
            use_cuda_native(x)
            and x.ndim == 3
            and L in (32, 64, 128, 256, 512, 1024)
            and h_ft.numel() in (L, x.shape[1] * L, x.numel())
        ):
            xc = _ensure_complex_contiguous(x, "x")
            hc = _ensure_complex_contiguous(h_ft.to(device=xc.device, dtype=xc.dtype), "h_ft")
            out = torch.empty_like(xc)
            sp, ds = _current_stream_info(xc.device)
            load_native().spectral_filter_1d_fused(_cap(xc, ds), _cap(hc, ds), _cap(out, ds), sp)
            return out
        return torch.fft.ifft(torch.fft.fft(x, dim=-1) * h_ft.to(device=x.device, dtype=x.dtype), dim=-1)

    @_spectral_filter_1d_op.register_fake
    def _spectral_filter_1d_fake(x: torch.Tensor, h_ft: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    def _sf1d_setup(ctx, inputs, output):
        x, h_ft = inputs
        ctx.save_for_backward(x, h_ft)

    def _sf1d_backward(ctx, grad_out):
        x, h_ft = ctx.saved_tensors
        gx = None
        gh = None
        if ctx.needs_input_grad[0]:
            gx = torch.ops.cplx_torch.spectral_filter_1d(grad_out, h_ft.conj())
        if ctx.needs_input_grad[1]:
            g_ft = torch.fft.fft(grad_out, dim=-1)
            x_ft = torch.fft.fft(x, dim=-1)
            raw_gh = (g_ft * x_ft.conj()) / float(x.shape[-1])
            # Reduce to match h_ft broadcast shape
            while raw_gh.ndim > h_ft.ndim:
                raw_gh = raw_gh.sum(dim=0)
            for dim in range(h_ft.ndim):
                if h_ft.shape[dim] == 1 and raw_gh.shape[dim] != 1:
                    raw_gh = raw_gh.sum(dim=dim, keepdim=True)
            gh = raw_gh
        return gx, gh

    _spectral_filter_1d_op.register_autograd(_sf1d_backward, setup_context=_sf1d_setup)


__all__ = ["register_custom_ops"]
