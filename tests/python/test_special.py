"""Accuracy and autograd tests for cplx_torch.special (CPU; same code runs on CUDA)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sp = pytest.importorskip("scipy.special")

from cplx_torch import special as S  # noqa: E402


def _zs(n=20000, lo=-6.0, hi=6.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, n) + 1j * rng.uniform(lo, hi, n)


def _rel(a, b):
    return np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))


def test_wofz_matches_scipy():
    z = np.concatenate([_zs(), _zs(5000, -40, 40, 1), np.linspace(-30, 30, 5001) + 0j, 1j * np.linspace(0, 5, 501)])
    got = S.wofz(torch.from_numpy(z)).numpy()
    ref = sp.wofz(z)
    ok = np.isfinite(ref)
    assert (np.isfinite(got) == np.isfinite(ref)).all()
    assert _rel(got[ok], ref[ok]) < 1e-11


def test_erf_erfc_match_scipy():
    z = _zs(20000, -6, 6)
    zt = torch.from_numpy(z)
    assert _rel(S.erf(zt).numpy(), sp.erf(z)) < 1e-11
    assert _rel(S.erfc(zt).numpy(), sp.erfc(z)) < 1e-11


def test_erf_small_argument_relative_accuracy():
    z = _zs(2000, -1e-3, 1e-3)
    assert _rel(S.erf(torch.from_numpy(z)).numpy(), sp.erf(z)) < 1e-13


def test_erfcx_real_axis_large():
    x = np.linspace(0.0, 200.0, 2001)
    got = S.erfcx(torch.from_numpy(x + 0j)).numpy()
    assert _rel(got.real, sp.erfcx(x)) < 1e-11


def test_gamma_matches_scipy_moderate_range():
    z = _zs(5000, -5, 5, 3)
    g = sp.gamma(z)
    k = np.isfinite(g) & (np.abs(g) > 1e-30) & (np.abs(g) < 1e30)
    got = S.gamma(torch.from_numpy(z)).numpy()
    assert _rel(got[k], g[k]) < 1e-9


def test_loggamma_real_part_and_factorial():
    x = np.arange(1, 30, dtype=np.float64)
    lg = S.loggamma(torch.from_numpy(x + 0j)).numpy()
    np.testing.assert_allclose(lg.real, sp.gammaln(x), rtol=1e-12, atol=1e-12)


def test_complex64_roundtrip_dtype_and_accuracy():
    z = torch.from_numpy(_zs(2000, -4, 4)).to(torch.complex64)
    out = S.erf(z)
    assert out.dtype == torch.complex64
    ref = sp.erf(z.numpy().astype(np.complex128))
    assert _rel(out.numpy(), ref) < 1e-5


def test_real_input_accepted():
    x = torch.linspace(-3, 3, 7, dtype=torch.float64)
    np.testing.assert_allclose(S.erf(x).real.numpy(), sp.erf(x.numpy()), rtol=1e-12, atol=1e-14)


def test_autograd_erf_derivative():
    z = torch.tensor([0.3 + 0.2j, -1.1 + 0.7j, 2.0 - 0.5j], dtype=torch.complex128, requires_grad=True)
    y = S.erf(z).real.sum()
    y.backward()
    # d/dz erf = 2/sqrt(pi) exp(-z^2); for real loss L=Re f, torch grad = conj(f'(z))
    expect = np.conj(2 / np.sqrt(np.pi) * np.exp(-(z.detach().numpy() ** 2)))
    np.testing.assert_allclose(z.grad.numpy(), expect, rtol=1e-9)
