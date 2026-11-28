"""End-to-end reliability, CPU fallback, WMMA Flash attention, multi-stream, and edge-case tests."""

from __future__ import annotations

import math
import pytest
import torch

import cplx_torch as ct
from cplx_torch import audio, comms, functional as CF, geometry, mri, nn as cnn, quantum, radar, spectral, vsa, wave


def test_gpu_info_schema():
    info_cpu = ct.gpu_info("cpu")
    assert info_cpu["sm_arch"] == "cpu"
    assert info_cpu["recommended_linear_precision"] == "native"
    if torch.cuda.is_available():
        info = ct.gpu_info()
        assert info["cuda_available"] is True
        assert info["native_available"] is True
        assert isinstance(info["compute_capability"], tuple)
        assert info["sm_arch"].startswith("sm_")


@pytest.mark.parametrize("S,D,causal", [
    (17, 16, False),
    (64, 32, True),
    (128, 64, False),
    (128, 64, True),
    (257, 64, True),
    (64, 128, False),
    (64, 48, True),
    (64, 50, False),  # non-multiple of 16 -> exercises SIMT fallback
])
def test_wmma_flash_modulus_attention_matches_eager(S: int, D: int, causal: bool):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(42)
    B, H = 2, 4
    q = torch.randn(B, H, S, D, dtype=torch.complex64, device="cuda") * 0.5
    k = torch.randn(B, H, S, D, dtype=torch.complex64, device="cuda") * 0.5
    v = torch.randn(B, H, S, D, dtype=torch.complex64, device="cuda") * 0.5

    ref = spectral.complex_attention(q, k, v, score_mode="abs", causal=causal)
    got = spectral.complex_attention(q, k, v, score_mode="abs_flash", causal=causal)
    got_simt = spectral.complex_attention(q, k, v, score_mode="abs_simt", causal=causal)

    # TF32 WMMA Flash accuracy is ~1e-3 relative; FP32 SIMT matches within 2e-4
    torch.testing.assert_close(got, ref, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(got_simt, ref, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("precision", ["native", "3m_f32", "3m_tf32", "3m_bf16", "3m_fp16", "3m_fp16_fast", "fp16_fast"])
def test_complex_linear_precisions_and_autograd(precision: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(7)
    x = torch.randn(32, 64, dtype=torch.complex64, device="cuda", requires_grad=True)
    layer = cnn.ComplexLinear(64, 48, bias=True, precision=precision).cuda()
    ref = torch.nn.functional.linear(x.detach(), layer.weight.detach(), layer.bias.detach())

    y = layer(x)
    tol = 2e-5 if precision in ("native", "3m_f32") else 2e-2
    torch.testing.assert_close(y.detach(), ref, atol=tol, rtol=tol)

    loss = (y.real.pow(2) + y.imag.pow(2)).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad.real).all() and torch.isfinite(x.grad.imag).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad.real).all()


@pytest.mark.parametrize("precision,fft_fp16", [
    ("cfloat", False),
    ("3m_bf16", False),
    ("3m_fp16", False),
    ("3m_fp16", True),
])
def test_spectral_conv2d_modes(precision: str, fft_fp16: bool):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(11)
    x = torch.randn(2, 8, 32, 32, dtype=torch.float32, device="cuda", requires_grad=True)
    conv = spectral.ComplexSpectralConv2d(8, 8, 8, 8, precision=precision, fft_fp16=fft_fp16).cuda()
    y = conv(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    if not fft_fp16:
        y.pow(2).mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_cpu_fallback_parity_and_autograd():
    """Verify every cplx_torch domain runs cleanly on CPU and matches CUDA outputs."""
    torch.manual_seed(123)
    z_cpu = torch.randn(4, 17, dtype=torch.complex64, requires_grad=True)
    b_cpu = torch.tensor([-0.1], dtype=torch.float32, requires_grad=True)
    y_mr = CF.modrelu(z_cpu, b_cpu)
    y_cd = CF.cardioid(z_cpu)
    y_zr = CF.zrelu(z_cpu)
    y_cr = CF.crelu(z_cpu)
    y_sg = CF.split_gelu(z_cpu)
    y_ms = CF.mod_silu(z_cpu)
    y_mt = CF.mod_tanh(z_cpu)
    y_sw = CF.mod_swiglu(z_cpu, z_cpu * 0.5)
    y_sm = CF.complex_softmax(z_cpu, dim=-1)
    y_ln = CF.complex_layernorm(z_cpu)
    y_rn = CF.complex_rmsnorm(z_cpu)

    # Autograd on CPU
    loss = (y_mr.abs().sum() + y_cd.abs().sum() + y_sg.abs().sum() + y_ln.abs().sum() + y_rn.abs().sum() + y_sw.abs().sum())
    loss.backward()
    assert z_cpu.grad is not None and torch.isfinite(z_cpu.grad.real).all()
    assert b_cpu.grad is not None and torch.isfinite(b_cpu.grad).all()

    # Additional CPU domain ops
    a_cpu = torch.polar(torch.full((2, 16, 8), 0.9), torch.rand(2, 16, 8))
    u_cpu = torch.randn(2, 16, 8, dtype=torch.complex64)
    sc_cpu = CF.complex_diag_scan(a_cpu, u_cpu)
    assert sc_cpu.shape == a_cpu.shape

    hv = torch.polar(torch.ones(3, 5, 32), torch.rand(3, 5, 32) * 6.28)
    mb_cpu = vsa.fhrr_multibind(hv)
    bn_cpu = vsa.fhrr_bundle(hv)
    pw_cpu = vsa.fhrr_fractional_power(hv[:, 0, :], 0.5)
    assert mb_cpu.shape == (3, 32) and bn_cpu.shape == (3, 32) and pw_cpu.shape == (3, 32)

    q_cpu = torch.randn(1, 2, 16, 16, dtype=torch.complex64)
    att_cpu = spectral.complex_attention(q_cpu, q_cpu, q_cpu, score_mode="abs_flash", causal=True)
    assert att_cpu.shape == q_cpu.shape

    ang = torch.linspace(0.0, 3.0, 32)
    c_cpu = wave.cis(ang)
    ky, kx = wave.wavenumber_grid_2d(16, 16, 0.1, 0.1, device="cpu")
    fld = torch.randn(1, 16, 16, dtype=torch.complex64)
    prop_cpu = wave.angular_spectrum_propagate(fld, kx, ky, 2.0, 0.5)
    assert c_cpu.shape == (32,) and prop_cpu.shape == fld.shape

    u_disk = torch.complex(torch.rand(8) * 0.4, torch.rand(8) * 0.4)
    v_disk = torch.complex(torch.rand(6) * 0.4, torch.rand(6) * 0.4)
    pd_cpu = geometry.poincare_dist_matrix(u_disk, v_disk)
    fs_cpu = geometry.fubini_study_cp1_matrix(u_disk, v_disk)
    q1 = torch.randn(8, 4); q2 = torch.randn(8, 4)
    qm_cpu = geometry.quat_mul(q1, q2)
    assert pd_cpu.shape == (8, 6) and fs_cpu.shape == (8, 6) and qm_cpu.shape == (8, 4)

    # Quantum, Audio, Comms, MRI, Radar on CPU
    sv = torch.zeros(16, dtype=torch.complex64); sv[0] = 1.0
    sv = quantum.apply_gate_1q(sv, quantum.hadamard(device="cpu"), 0)
    sv = quantum.apply_cnot(sv, 0, 1)
    pe = quantum.pauli_expectation(sv, "ZZII")
    assert abs(float(pe.item()) - 1.0) < 1e-5

    spec_in = torch.randn(1, 8, 8, dtype=torch.complex64)
    df_w = torch.randn(1, 8, 8, 9, dtype=torch.complex64)
    df_out = audio.complex_deep_filter(spec_in, df_w, 3, 3)
    assert df_out.shape == spec_in.shape

    H_ch = torch.randn(4, 8, 4, dtype=torch.complex64)
    y_rx = torch.randn(4, 8, 2, dtype=torch.complex64)
    eq_cpu = comms.mimo_mmse_equalize(H_ch, y_rx)
    assert eq_cpu.shape == (4, 4, 2)

    grid = torch.randn(1, 16, 16, dtype=torch.complex64)
    traj = torch.rand(12, 2) * 16.0
    nu_cpu = mri.kb_nufft_2d_interp(grid, traj)
    assert nu_cpu.shape == (1, 12)

    pix = torch.randn(8, 3); ant = torch.randn(4, 3); rp = torch.randn(4, 16, dtype=torch.complex64)
    sar_cpu = radar.sar_backprojection_2d(pix, ant, rp, r0=0.0, dr=0.5, center_freq_hz=1e9)
    assert sar_cpu.shape == (8,)

    # Cross-check CPU vs CUDA parity on key ops when GPU is available
    if torch.cuda.is_available():
        torch.testing.assert_close(y_mr.detach(), CF.modrelu(z_cpu.detach().cuda(), b_cpu.detach().cuda()).cpu(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_ln.detach(), CF.complex_layernorm(z_cpu.detach().cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(sc_cpu, CF.complex_diag_scan(a_cpu.cuda(), u_cpu.cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mb_cpu, vsa.fhrr_multibind(hv.cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(bn_cpu, vsa.fhrr_bundle(hv.cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(pd_cpu, geometry.poincare_dist_matrix(u_disk.cuda(), v_disk.cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(eq_cpu, comms.mimo_mmse_equalize(H_ch.cuda(), y_rx.cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(nu_cpu, mri.kb_nufft_2d_interp(grid.cuda(), traj.cuda()).cpu(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(sar_cpu, radar.sar_backprojection_2d(pix.cuda(), ant.cuda(), rp.cuda(), 0.0, 0.5, 1e9).cpu(), atol=1e-4, rtol=1e-4)


def test_zero_size_non_contiguous_conjugate_and_multistream_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # Zero-size tensors
    empty = torch.empty(0, 8, dtype=torch.complex64, device="cuda")
    bias = torch.zeros(1, dtype=torch.float32, device="cuda")
    assert CF.modrelu(empty, bias).shape == (0, 8)
    assert CF.cardioid(empty).shape == (0, 8)
    assert CF.rotary(empty, torch.empty(0, 8, device="cuda"), torch.empty(0, 8, device="cuda")).shape == (0, 8)

    # Strided non-contiguous + conjugate view inputs
    base = torch.randn(8, 16, dtype=torch.complex64, device="cuda")
    strided = base.t().conj()  # non-contiguous AND conjugate view
    assert not strided.is_contiguous() and strided.is_conj()
    got = CF.cardioid(strided)
    ref = CF.cardioid(strided.resolve_conj().contiguous())
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    # Multi-stream concurrent isolation
    streams = [torch.cuda.Stream() for _ in range(4)]
    inputs = [torch.randn(1024, 64, dtype=torch.complex64, device="cuda") for _ in range(4)]
    outs = [None] * 4
    for i, s in enumerate(streams):
        with torch.cuda.stream(s):
            outs[i] = CF.complex_rmsnorm(CF.cardioid(inputs[i]))
    torch.cuda.synchronize()
    for i in range(4):
        ref_i = CF.complex_rmsnorm(CF.cardioid(inputs[i]))
        torch.testing.assert_close(outs[i], ref_i, atol=1e-5, rtol=1e-5)
