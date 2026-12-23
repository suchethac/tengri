# SPDX-License-Identifier: BSD-3-Clause
"""Plain-numpy float64 band response of a unit-luminosity line, outside tengri (#4255).

A line is a Gaussian in ln(lambda) of width ``sigma / c`` at the observed wavelength
``(1 + z) lambda_0``; its L_nu is ``N(u) lambda_rest / c`` per unit luminosity, and the band is
the photon-weighted (``1/lambda``) or energy-weighted (``1/lambda^2``) mean through a
piecewise-linear filter. The integral runs on a dense grid over +-12 sigma.
"""

from __future__ import annotations

import numpy as np

_C_AA_S = 2.99792458e18
_C_KMS = 2.99792458e5
N_GRID = 40001


def gaussian_line_band(lam0, sigma_kms, z, fw, ft, *, energy=False):
    """Band response [1/Hz] of a unit line luminosity [erg/s], ``fw``/``ft`` unpadded."""
    fw = np.asarray(fw, dtype=np.float64)
    ft = np.asarray(ft, dtype=np.float64)
    lam0 = np.float64(lam0)
    keep = fw > 0.0
    fw, ft = fw[keep], ft[keep]
    weight = (lambda x: x**-2.0) if energy else (lambda x: 1.0 / x)
    den = np.trapezoid(ft * weight(fw), fw)
    center = np.log((1.0 + z) * lam0)
    s = sigma_kms / _C_KMS
    u = np.linspace(center - 12 * s, center + 12 * s, N_GRID)
    x = np.exp(u)
    gauss = np.exp(-0.5 * ((u - center) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))
    trans = np.interp(x, fw, ft, left=0.0, right=0.0)
    return np.trapezoid(gauss * (x / (1.0 + z)) / _C_AA_S * trans * weight(x) * x, u) / den
