"""GPU Quantum Statevector Simulation, Pauli Expectations & Differentiable PQCs."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from . import _cpu_fallback as _cpu
from ._loader import load_native
from .device import use_cuda_native
from .functional import _cap, _current_stream_info, _ensure_complex_contiguous


def hadamard(dtype: torch.dtype = torch.complex64, device: torch.device | str | None = None) -> torch.Tensor:
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
    s = 1.0 / math.sqrt(2.0)
    return torch.tensor([[s, s], [s, -s]], dtype=dtype, device=dev)


def cnot_gate(dtype: torch.dtype = torch.complex64, device: torch.device | str | None = None) -> torch.Tensor:
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
    return torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=dtype,
        device=dev,
    )


def rz_gate(theta: torch.Tensor | float, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    th = theta if isinstance(theta, torch.Tensor) else torch.tensor(float(theta), dtype=torch.float32)
    c = torch.cos(0.5 * th)
    s = torch.sin(0.5 * th)
    z = torch.zeros_like(c)
    row0 = torch.stack((torch.complex(c, -s), torch.complex(z, z)), dim=-1)
    row1 = torch.stack((torch.complex(z, z), torch.complex(c, s)), dim=-1)
    return torch.stack((row0, row1), dim=-2).to(dtype)


def ry_gate(theta: torch.Tensor | float, dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    th = theta if isinstance(theta, torch.Tensor) else torch.tensor(float(theta), dtype=torch.float32)
    c = torch.cos(0.5 * th)
    s = torch.sin(0.5 * th)
    return torch.complex(
        torch.stack((torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2),
        torch.zeros((2, 2), dtype=c.dtype, device=c.device),
    ).to(dtype)


class _QuantumGate1QFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, sv: torch.Tensor, u2x2: torch.Tensor, target_qubit: int, inplace: bool) -> torch.Tensor:
        sc = _ensure_complex_contiguous(sv, "sv")
        uc = _ensure_complex_contiguous(u2x2, "u2x2")
        dim_n = sc.shape[-1]
        num_qubits = int(round(math.log2(dim_n)))
        if (1 << num_qubits) != dim_n:
            raise ValueError(f"Last dim must be 2^n, got {dim_n}")
        out = sc if (inplace and not any(ctx.needs_input_grad)) else torch.empty_like(sc)
        sp, ds = _current_stream_info(sc.device)
        load_native().quantum_gate_1q(_cap(sc, ds), _cap(out, ds), _cap(uc, ds), num_qubits, int(target_qubit), sp)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(out if ctx.needs_input_grad[1] else None, sc if ctx.needs_input_grad[1] else None, uc)
        ctx.num_qubits = num_qubits
        ctx.target_qubit = int(target_qubit)
        ctx.sv_shape = sc.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        _, sc, uc = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        g_sv = None
        sp, ds = _current_stream_info(gc.device)
        if ctx.needs_input_grad[0]:
            u_h = uc.conj().transpose(-2, -1).contiguous()
            g_sv = torch.empty_like(gc)
            load_native().quantum_gate_1q(
                _cap(gc, ds), _cap(g_sv, ds), _cap(u_h, ds), ctx.num_qubits, ctx.target_qubit, sp
            )
        g_u = None
        if ctx.needs_input_grad[1]:
            # Exact contraction over partner pairs via view
            b_flat = gc.numel() // gc.shape[-1]
            pre = 1 << (ctx.num_qubits - 1 - ctx.target_qubit)
            post = 1 << ctx.target_qubit
            g_v = gc.view(b_flat, pre, 2, post)
            s_v = sc.view(b_flat, pre, 2, post)
            # out = U @ s -> dU[i, j] = sum g[i] * conj(s[j])
            g_u = torch.einsum("bpid,bpjd->ij", g_v, s_v.conj()).contiguous()
        return g_sv, g_u, None, None


class _QuantumGate2QFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, sv: torch.Tensor, u4x4: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
        sc = _ensure_complex_contiguous(sv, "sv")
        uc = _ensure_complex_contiguous(u4x4, "u4x4")
        dim_n = sc.shape[-1]
        num_qubits = int(round(math.log2(dim_n)))
        if (1 << num_qubits) != dim_n:
            raise ValueError(f"Last dim must be 2^n, got {dim_n}")
        out = torch.empty_like(sc)
        sp, ds = _current_stream_info(sc.device)
        load_native().quantum_gate_2q(_cap(sc, ds), _cap(out, ds), _cap(uc, ds), num_qubits, int(q0), int(q1), sp)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(uc)
        ctx.num_qubits = num_qubits
        ctx.q0 = int(q0)
        ctx.q1 = int(q1)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None]:
        (uc,) = ctx.saved_tensors
        gc = _ensure_complex_contiguous(grad_out, "grad_out")
        u_h = uc.conj().transpose(-2, -1).contiguous()
        g_sv = torch.empty_like(gc)
        sp, ds = _current_stream_info(gc.device)
        load_native().quantum_gate_2q(
            _cap(gc, ds), _cap(g_sv, ds), _cap(u_h, ds), ctx.num_qubits, ctx.q0, ctx.q1, sp
        )
        return g_sv, None, None, None


def apply_gate_1q(sv: torch.Tensor, u2x2: torch.Tensor, target_qubit: int, inplace: bool = False) -> torch.Tensor:
    """Apply 2x2 unitary gate to `target_qubit` across bit position (1 << target_qubit)."""
    if not use_cuda_native(sv):
        return _cpu.quantum_gate_1q(sv, u2x2, int(target_qubit))
    return _QuantumGate1QFn.apply(sv, u2x2, target_qubit, inplace)


def apply_gate_2q(sv: torch.Tensor, u4x4: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
    """Apply 4x4 unitary gate to qubits (q0, q1)."""
    if not use_cuda_native(sv):
        return _cpu.quantum_gate_2q(sv, u4x4, int(q0), int(q1))
    return _QuantumGate2QFn.apply(sv, u4x4, q0, q1)


def apply_cnot(sv: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """Apply CNOT entangling gate (control, target)."""
    return apply_gate_2q(sv, cnot_gate(dtype=sv.dtype, device=sv.device), control, target)


def _parse_pauli_string(pauli: str) -> tuple[int, int, int]:
    """Encode little-endian Pauli string where char idx i acts on qubit i."""
    z_mask = 0
    x_mask = 0
    y_count = 0
    for q, ch in enumerate(pauli.upper()):
        if ch == "I":
            continue
        elif ch == "Z":
            z_mask |= (1 << q)
        elif ch == "X":
            x_mask |= (1 << q)
        elif ch == "Y":
            x_mask |= (1 << q)
            z_mask |= (1 << q)
            y_count += 1
        else:
            raise ValueError(f"Unknown Pauli char {ch!r}; expected I/X/Y/Z")
    return z_mask, x_mask, y_count


class _QuantumPauliExpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, sv: torch.Tensor, z_mask: int, x_mask: int, y_count: int) -> torch.Tensor:
        sc = _ensure_complex_contiguous(sv, "sv")
        s2 = sc.reshape(1, -1) if sc.ndim == 1 else sc.reshape(-1, sc.shape[-1])
        out = torch.empty((s2.shape[0],), dtype=torch.float32, device=sc.device)
        sp, ds = _current_stream_info(sc.device)
        load_native().quantum_pauli_exp(_cap(s2, ds), _cap(out, ds), int(z_mask), int(x_mask), int(y_count), sp)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(sc)
        ctx.z_mask = int(z_mask)
        ctx.x_mask = int(x_mask)
        ctx.y_count = int(y_count)
        return out.squeeze(0) if sc.ndim == 1 else out.reshape(sc.shape[:-1])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        (sc,) = ctx.saved_tensors
        dim_n = sc.shape[-1]
        idx = torch.arange(dim_n, device=sc.device, dtype=torch.int64)
        partner = idx ^ ctx.x_mask
        # Count parity of (partner & z_mask)
        masked = partner & ctx.z_mask
        par = torch.zeros_like(idx)
        n_q = int(round(math.log2(dim_n)))
        for bit in range(n_q):
            par ^= (masked >> bit) & 1
        sgn = torch.where(par == 0, 1.0, -1.0).to(torch.float32)
        ymod = ctx.y_count % 4
        phase = [1.0 + 0j, 1j, -1.0 + 0j, -1j][ymod]
        p_sv = sc[..., partner] * (sgn * phase)
        # Re(<psi | P | psi>) derivative wrt psi is 2 * P |psi> (Hermitian P)
        g_exp = grad_out.unsqueeze(-1).float() if grad_out.ndim > 0 else grad_out.float()
        return (2.0 * g_exp * p_sv).to(sc.dtype), None, None, None


def pauli_expectation(sv: torch.Tensor, pauli: str) -> torch.Tensor:
    """Zero-copy GPU Pauli string expectation <psi | P | psi> (e.g. 'ZIXY' for qubit 0..n-1)."""
    zm, xm, yc = _parse_pauli_string(pauli)
    if not use_cuda_native(sv):
        return _cpu.quantum_pauli_exp(sv, zm, xm, yc)
    return _QuantumPauliExpFn.apply(sv, zm, xm, yc)


class ParameterizedQuantumCircuit(nn.Module):
    """Differentiable Variational / Hardware-Efficient Quantum Circuit layer on GPU statevectors."""

    def __init__(self, num_qubits: int, layers: int = 2, dtype: torch.dtype = torch.complex64) -> None:
        super().__init__()
        self.num_qubits = int(num_qubits)
        self.layers = int(layers)
        self.dtype = dtype
        # RY + RZ rotation angles per qubit per layer
        self.theta = nn.Parameter(torch.randn((layers, num_qubits, 2), dtype=torch.float32) * 0.1)

    def forward(self, sv: torch.Tensor) -> torch.Tensor:
        cur = sv
        cnot = cnot_gate(dtype=self.dtype, device=sv.device)
        for l in range(self.layers):
            for q in range(self.num_qubits):
                cur = apply_gate_1q(cur, ry_gate(self.theta[l, q, 0], dtype=self.dtype), q)
                cur = apply_gate_1q(cur, rz_gate(self.theta[l, q, 1], dtype=self.dtype), q)
            for q in range(self.num_qubits - 1):
                cur = apply_gate_2q(cur, cnot, q, q + 1)
        return cur
