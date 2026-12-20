"""Complex-argument special functions (pure PyTorch, differentiable, CPU/CUDA).

``torch.special`` has no complex ``erf``/Faddeeva/``loggamma``. This module adds them with
documented accuracy (see ``tests/python/test_special.py``). Internals run in
``complex128`` and the result is cast back to the input dtype, so ``complex64`` inputs get
full single-precision accuracy. All functions are holomorphic compositions of torch ops,
so ``torch.autograd`` works.

Functions: ``wofz`` (Faddeeva w(z)), ``erf``, ``erfc``, ``erfcx``, ``loggamma``, ``gamma``.
"""

from __future__ import annotations

import math

import torch

__all__ = ["wofz", "erf", "erfc", "erfcx", "loggamma", "gamma"]

_SQRT_PI = math.sqrt(math.pi)


def _weideman_coeffs(n: int) -> tuple[float, torch.Tensor]:
    """Weideman (SIAM Rev. 1994) rational-expansion coefficients for the Faddeeva function."""
    m = 2 * n
    m2 = 2 * m
    k = torch.arange(-m + 1, m, dtype=torch.float64)
    length = math.sqrt(n / math.sqrt(2.0))
    theta = k * math.pi / m
    t = length * torch.tan(theta / 2.0)
    f = torch.exp(-(t**2)) * (length**2 + t**2)
    f = torch.cat([torch.zeros(1, dtype=torch.float64), f])
    a = torch.fft.fft(torch.fft.fftshift(f)).real / m2
    a = torch.flip(a[1 : n + 1], dims=[0])
    return length, a.clone()


_N_WEIDEMAN = 36
_L, _A = _weideman_coeffs(_N_WEIDEMAN)
_CF_THRESHOLD = 12.0  # |z| above this: Laplace continued fraction


def _to_c128(z: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(z):
        z = torch.as_tensor(z)
    if not z.is_complex():
        z = z.to(torch.float64) if z.dtype not in (torch.float32, torch.float64) else z
        z = torch.complex(z.to(torch.float64), torch.zeros_like(z, dtype=torch.float64))
    return z.to(torch.complex128)


def _out_dtype(z: torch.Tensor) -> torch.dtype:
    if torch.is_tensor(z) and z.is_complex():
        return z.dtype
    if torch.is_tensor(z) and z.dtype == torch.float32:
        return torch.complex64
    return torch.complex128


def _wofz_upper(z: torch.Tensor) -> torch.Tensor:
    """w(z) for Im z >= 0 (complex128)."""
    L = _L
    iz = 1j * z
    den = L - iz
    Z = (L + iz) / den
    a = _A.to(z.device)
    p = torch.zeros_like(z) + a[0]
    for c in a[1:]:
        p = p * Z + c
    w_weid = 2.0 * p / den**2 + (1.0 / _SQRT_PI) / den
    # Laplace continued fraction for large |z|: w ~ (i/sqrt(pi)) / (z - (1/2)/(z - 1/(z - (3/2)/(z - ...))))
    zz = torch.where(z.abs() > _CF_THRESHOLD, z, torch.full_like(z, _CF_THRESHOLD + 0j))
    cf = zz
    for k in range(40, 0, -1):
        cf = zz - (k / 2.0) / cf
    w_cf = (1j / _SQRT_PI) / cf
    return torch.where(z.abs() > _CF_THRESHOLD, w_cf, w_weid)


def wofz(z: torch.Tensor) -> torch.Tensor:
    """Faddeeva function w(z) = exp(-z^2) erfc(-i z) for any complex z."""
    out_dt = _out_dtype(z)
    zc = _to_c128(z)
    upper = zc.imag >= 0
    zu = torch.where(upper, zc, -zc)
    wu = _wofz_upper(zu)
    # Im z < 0: w(z) = 2 exp(-z^2) - w(-z)
    w = torch.where(upper, wu, 2.0 * torch.exp(-(zc**2)) - wu)
    return w.to(out_dt)


def erfc(z: torch.Tensor) -> torch.Tensor:
    """Complementary error function for complex z."""
    out_dt = _out_dtype(z)
    zc = _to_c128(z)
    right = zc.real >= 0
    zr = torch.where(right, zc, -zc)
    # erfc(z) = exp(-z^2) w(i z), Re z >= 0 <=> Im(iz) >= 0
    val = torch.exp(-(zr**2)) * _wofz_upper(1j * zr)
    res = torch.where(right, val, 2.0 - val)
    small = zc.abs() < 1.0
    res = torch.where(small, 1.0 - _erf_series(zc), res)
    return res.to(out_dt)


def erfcx(z: torch.Tensor) -> torch.Tensor:
    """Scaled complementary error function exp(z^2) erfc(z) (no overflow for Re z >= 0)."""
    out_dt = _out_dtype(z)
    zc = _to_c128(z)
    right = zc.real >= 0
    zr = torch.where(right, zc, zc)
    val_r = _wofz_upper(1j * torch.where(right, zc, -zc))
    val = torch.where(right, val_r, 2.0 * torch.exp(zc**2) - val_r)
    return val.to(out_dt)


def _erf_series(z: torch.Tensor, terms: int = 40) -> torch.Tensor:
    z2 = z * z
    term = z.clone()
    acc = z.clone()
    for n in range(1, terms):
        term = -term * z2 / n
        acc = acc + term / (2 * n + 1)
    return (2.0 / _SQRT_PI) * acc


def erf(z: torch.Tensor) -> torch.Tensor:
    """Error function for complex z."""
    out_dt = _out_dtype(z)
    zc = _to_c128(z)
    right = zc.real >= 0
    zr = torch.where(right, zc, -zc)
    big = 1.0 - torch.exp(-(zr**2)) * _wofz_upper(1j * zr)
    big = torch.where(right, big, -big)
    res = torch.where(zc.abs() < 1.0, _erf_series(zc), big)
    return res.to(out_dt)


_LANCZOS_G = 7.0
_LANCZOS = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
]


def loggamma(z: torch.Tensor) -> torch.Tensor:
    """log Gamma(z) for complex z.

    The real part is accurate everywhere (poles at 0, -1, -2, ... give +inf). The imaginary
    part is accurate modulo 2*pi (``exp(loggamma(z)) == gamma(z)`` always holds); it is not
    guaranteed to follow scipy's continuous branch for large |Im z| or Re z < 0.
    """
    out_dt = _out_dtype(z)
    zc = _to_c128(z)
    refl = zc.real < 0.5
    zz = torch.where(refl, 1.0 - zc, zc) - 1.0
    x = torch.full_like(zz, _LANCZOS[0])
    for i in range(1, 9):
        x = x + _LANCZOS[i] / (zz + i)
    t = zz + _LANCZOS_G + 0.5
    direct = 0.5 * math.log(2 * math.pi) + (zz + 0.5) * torch.log(t) - t + torch.log(x)
    # reflection: Gamma(z) Gamma(1-z) = pi / sin(pi z)
    refl_val = math.log(math.pi) - torch.log(torch.sin(math.pi * zc)) - direct
    return torch.where(refl, refl_val, direct).to(out_dt)


def gamma(z: torch.Tensor) -> torch.Tensor:
    """Gamma function for complex z (exp of :func:`loggamma`)."""
    return torch.exp(loggamma(z))
