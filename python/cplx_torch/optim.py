"""Complex-aware optimizers (Phase-Equivariant Wirtinger AdamW supporting cbf16 pairs)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import torch

from ._loader import is_native_available, load_native
from .functional import _cap, _current_stream_info


class ComplexAdamW(torch.optim.Optimizer):
    """AdamW optimizer supporting real, complex32/64/128, and bfloat16 (..., 2) complex parameters.

    When phase_equivariant=True (default), complex parameters track a scalar Wirtinger
    second moment v_t = beta2 * v_{t-1} + (1 - beta2) * (g_r^2 + g_i^2), scaling both
    real and imaginary gradient directions identically to preserve exact phase equivariance.

    On CUDA with the native ``cplx_ops`` library loaded, complex parameters are updated via
    a fused multi-tensor CUDA kernel (``adamw_step_multi``) and real float32 parameters use
    vectorized ``_foreach_*`` kernels.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        phase_equivariant: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            phase_equivariant=phase_equivariant,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        native_ok = is_native_available()
        native = load_native() if native_ok else None

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            pe = bool(group["phase_equivariant"])

            # Buckets for batched GPU fast paths:
            # cplx_buckets[(device, dtype, step)] -> (ps, gs, ms, vs)
            cplx_buckets: dict[tuple[torch.device, torch.dtype, int], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = defaultdict(lambda: ([], [], [], []))
            # real_f32_buckets[(device, step)] -> (ps, gs, ms, vs)
            real_f32_buckets: dict[tuple[torch.device, int], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = defaultdict(lambda: ([], [], [], []))

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                is_native_cplx = p.is_complex() and grad.is_complex()
                is_bf16_pair = (
                    not is_native_cplx
                    and pe
                    and p.dtype == torch.bfloat16
                    and p.ndim >= 2
                    and p.shape[-1] == 2
                )

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if is_native_cplx:
                        state["exp_avg"] = torch.zeros((*p.shape, 2), dtype=torch.float32, device=p.device)
                        v_shape = p.shape if pe else (*p.shape, 2)
                        state["exp_avg_sq"] = torch.zeros(v_shape, dtype=torch.float32, device=p.device)
                    else:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        v_shape = p.shape[:-1] if is_bf16_pair else p.shape
                        state["exp_avg_sq"] = torch.zeros(v_shape, dtype=torch.float32, device=p.device)

                state["step"] += 1
                step = int(state["step"])
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                # Fast path 1: Fused multi-tensor CUDA kernel for complex & cbf16-pair parameters
                if (
                    native is not None
                    and (is_native_cplx or is_bf16_pair)
                    and p.is_cuda
                    and p.is_contiguous()
                    and m.is_contiguous()
                    and v.is_contiguous()
                ):
                    g_use = grad.resolve_conj().contiguous() if (grad.is_conj() or not grad.is_contiguous()) else grad
                    if g_use.dtype == p.dtype:
                        ps, gs, ms, vs = cplx_buckets[(p.device, p.dtype, step)]
                        ps.append(p)
                        gs.append(g_use)
                        ms.append(m)
                        vs.append(v)
                        continue

                # Fast path 2: Vectorized _foreach_* for standard real float32 CUDA parameters
                if (
                    not is_native_cplx
                    and not is_bf16_pair
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and grad.dtype == torch.float32
                ):
                    ps, gs, ms, vs = real_f32_buckets[(p.device, step)]
                    ps.append(p)
                    gs.append(grad)
                    ms.append(m)
                    vs.append(v)
                    continue

                # Fallback eager path (CPU, non-contiguous, or mixed real dtypes)
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                if is_native_cplx:
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    g_r = torch.view_as_real(grad.resolve_conj()).float()
                    m.mul_(beta1).add_(g_r, alpha=1.0 - beta1)
                    if pe:
                        g_sq = g_r[..., 0].pow(2) + g_r[..., 1].pow(2)
                        v.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                        denom = (v / bc2).sqrt().add_(eps).unsqueeze(-1)
                    else:
                        v.mul_(beta2).addcmul_(g_r, g_r, value=1.0 - beta2)
                        denom = (v / bc2).sqrt().add_(eps)
                    delta = (m / denom) * (lr / bc1)
                    upd = torch.view_as_complex(delta.contiguous()).to(p.dtype)
                    p.sub_(upd)
                else:
                    p_f = p.float()
                    if wd != 0.0:
                        p_f.mul_(1.0 - lr * wd)
                    g_f = grad.float()
                    m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    if is_bf16_pair:
                        g_sq = g_f[..., 0].pow(2) + g_f[..., 1].pow(2)
                        v.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                        denom = (v / bc2).sqrt().add_(eps).unsqueeze(-1)
                    else:
                        v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                        denom = (v / bc2).sqrt().add_(eps)
                    p_f.addcdiv_(m, denom, value=-lr / bc1)
                    p.copy_(p_f.to(p.dtype))

            # Execute batched fused CUDA updates for complex parameters
            if native is not None and cplx_buckets:
                for (dev, _dtype, step), (ps, gs, ms, vs) in cplx_buckets.items():
                    bc1 = 1.0 - beta1 ** step
                    bc2 = 1.0 - beta2 ** step
                    step_size = lr / bc1
                    inv_bc2 = 1.0 / bc2
                    sp, ds = _current_stream_info(dev)
                    native.adamw_step_multi(
                        [_cap(t, ds) for t in ps],
                        [_cap(t, ds) for t in gs],
                        [_cap(t, ds) for t in ms],
                        [_cap(t, ds) for t in vs],
                        lr,
                        beta1,
                        beta2,
                        eps,
                        wd,
                        step_size,
                        inv_bc2,
                        1 if pe else 0,
                        sp,
                    )

            # Execute vectorized _foreach_* updates for real float32 CUDA parameters
            for (_dev, step), (ps, gs, ms, vs) in real_f32_buckets.items():
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_mul_(ms, beta1)
                torch._foreach_add_(ms, gs, alpha=1.0 - beta1)
                torch._foreach_mul_(vs, beta2)
                torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
                denom = torch._foreach_sqrt(vs)
                torch._foreach_div_(denom, bc2 ** 0.5)
                torch._foreach_add_(denom, eps)
                torch._foreach_addcdiv_(ps, ms, denom, value=-lr / bc1)

        return loss
