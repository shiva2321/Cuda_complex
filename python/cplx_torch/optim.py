"""Complex-aware optimizers (Phase-Equivariant Wirtinger AdamW supporting cbf16 pairs)."""

from __future__ import annotations

import math
from typing import Iterable

import torch


class ComplexAdamW(torch.optim.Optimizer):
    """AdamW optimizer supporting real, complex32/64/128, and bfloat16 (..., 2) complex parameters.

    When phase_equivariant=True (default), complex parameters track a scalar Wirtinger
    second moment v_t = beta2 * v_{t-1} + (1 - beta2) * (g_r^2 + g_i^2), scaling both
    real and imaginary gradient directions identically to preserve exact phase equivariance.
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

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            pe = group["phase_equivariant"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if p.is_complex() and grad.is_complex():
                    state = self.state[p]
                    is_pe_c = pe
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros(
                            (*p.shape, 2), dtype=torch.float32, device=p.device
                        )
                        v_shape = p.shape if is_pe_c else (*p.shape, 2)
                        state["exp_avg_sq"] = torch.zeros(v_shape, dtype=torch.float32, device=p.device)

                    state["step"] += 1
                    step = state["step"]
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    g_r = torch.view_as_real(grad.resolve_conj()).float()
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g_r, alpha=1.0 - beta1)
                    if is_pe_c:
                        g_sq = g_r[..., 0].pow(2) + g_r[..., 1].pow(2)
                        v.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                        bc1 = 1.0 - beta1 ** step
                        bc2 = 1.0 - beta2 ** step
                        denom = (v / bc2).sqrt().add_(eps).unsqueeze(-1)
                    else:
                        v.mul_(beta2).addcmul_(g_r, g_r, value=1.0 - beta2)
                        bc1 = 1.0 - beta1 ** step
                        bc2 = 1.0 - beta2 ** step
                        denom = (v / bc2).sqrt().add_(eps)

                    step_size = lr / bc1
                    delta = (m / denom) * step_size
                    upd = torch.view_as_complex(delta.contiguous()).to(p.dtype)
                    p.sub_(upd)
                else:
                    # Standard real or bfloat16 (..., 2) parameter
                    is_bf16_pair = (pe and p.dtype == torch.bfloat16 and p.ndim >= 2 and p.shape[-1] == 2)
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        v_shape = p.shape[:-1] if is_bf16_pair else p.shape
                        state["exp_avg_sq"] = torch.zeros(v_shape, dtype=torch.float32, device=p.device)

                    state["step"] += 1
                    step = state["step"]
                    p_f = p.float()
                    if wd != 0.0:
                        p_f.mul_(1.0 - lr * wd)
                    g_f = grad.float()
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    if is_bf16_pair:
                        g_sq = g_f[..., 0].pow(2) + g_f[..., 1].pow(2)
                        v.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                        bc1 = 1.0 - beta1 ** step
                        bc2 = 1.0 - beta2 ** step
                        denom = (v / bc2).sqrt().add_(eps).unsqueeze(-1)
                    else:
                        v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                        bc1 = 1.0 - beta1 ** step
                        bc2 = 1.0 - beta2 ** step
                        denom = (v / bc2).sqrt().add_(eps)
                    p_f.addcdiv_(m, denom, value=-lr / bc1)
                    p.copy_(p_f.to(p.dtype))
        return loss
