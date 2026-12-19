# SPDX-License-Identifier: BSD-3-Clause
"""Cross-validation: the H2 power-law kernel against Togi & Smith (2016) Table 4.

Togi & Smith fit a power-law temperature distribution ``dN = m T^-n dT`` to the
Spitzer/IRS pure-rotational H2 lines of the SINGS galaxies, radio galaxies,
ULIRGs and dwarfs, and quote a fitted slope ``n`` and a lower cutoff ``T_l`` per
galaxy (Table 4 for SINGS). NGC 5033 is the paper's worked example (§4.1.1,
§4.2.1; Figures 1, 3 and 8): its S(0) to S(3) fluxes are all detected with
quoted errors, Table 4 gives its slope and warm-gas fraction, and §4.2.1 states
its model mass in the text.

Data (all from the paper; the arXiv sources of Tables 1, 2 and 4 are
``sample_table1.tex``, ``sample_table2.tex`` and ``sample_table4.tex``):

* fluxes, ``10^-17 W m^-2``: S(0) 3.66 (0.35), S(1) 18.20 (1.04),
  S(2) 6.35 (0.31), S(3) 12.69 (1.91) — Table 2, columns 2 to 5, row N5033.
* distance 14.8 Mpc — Table 1, column 2 (note 3: KINGFISH distances).
* fitted slope ``n = 4.65`` and lower cutoff ``T_l = 51 K`` — Table 4,
  columns 3 and 2.
* warm-gas fraction ``M(T > 100 K)/M_total = 8.56 %`` — Table 4, column 4.
* total model mass ``1.9 x 10^8 Msun`` at ``T_l = 51 K`` — §4.2.1 text.

Conventions, each matched here to the source that states it:

* **Upper temperature ``T_u = 2000 K``** — §4.1.1, "we fixed the upper
  temperature of the power law model distribution at ``T_u = 2000 K``". Passed
  to :func:`~tengri.components.molecular.h2.build_static` as ``t_high``.
* **Ortho-to-para ratio in LTE**, from the spin degeneracy ``g_J = 3(2J+1)`` on
  the ortho ladder — §3, equations (5) to (7) and the partition functions
  ``Z_p``/``Z_o``. That is the kernel's ``opr_frac = 1`` (the factor is applied
  relative to equilibrium), so the ``t_eq = 1000 K`` break is inert here.
* **Mass without helium** — §2.2 reduces the compiled gas masses by 1.36 "to
  remove the mass contribution of Helium and other heavy elements", and
  equation (16) is ``M = n_tot m_H2``. The kernel's ``log_mass`` is H2 only
  (``m_H2 = 2 (m_p + m_e)``), so the two mass scales are the same object.
* **Optically thin, isotropic emission** — equation (8) is
  ``F_j = h nu A N_{j+2} Omega / (4 pi)`` with ``n_tot = N_tot Omega d^2``
  (equation 15), i.e. ``F = L / (4 pi d^2)``, which is how the kernel's
  luminosity is converted to a flux below.
* **Temperature window of the mass.** ``T_u`` is theirs; the lower edge is
  100 K because the kernel's level ladder starts at the 100 K floor of its
  collision-rate table (``load_h2_levels`` refuses a lower node), while their
  per-galaxy ``T_l = 51 K`` is a free parameter of their fit. The window
  ``[100 K, 2000 K]`` is exactly their ``M(T > 100 K)`` (Table 4, column 4),
  and the lines barely see the ``51 K < T < 100 K`` tail they add: §4.2.1 and
  the Figure 4 caption state that below ~50 K the model flux ratios do not
  change. So the slope is comparable with theirs and the mass is comparable
  with their warm-gas mass, not with their extrapolated total.

Quoted 1-sigma errors. The paper gives no per-galaxy error on ``n`` or on the
warm mass (columns 2 to 4 of Table 4 carry none); what it quotes is the SINGS
dispersion ``n_bar = 4.84 +/- 0.61`` (§4.1.2, Figure 2) and a factor 2.2
(0.34 dex) scatter on the recovered model mass (§5). Those, combined in
quadrature with the covariance error of this fit, are the tolerances below.
Their sign convention for the flux errors is the tables' own (1 sigma).

Measured (2026-12-19): slope 4.93 +/- 0.10 against their 4.65; log10 warm mass
7.34 +/- 0.04 against their 7.21; chi^2 6.94 over 2 dof. The slope is 2.7 sigma of
this fit's own error from theirs and the mass 0.13 dex above, both inside the
paper's dispersions; a likely cause is the lower edge (their free 51 K, our fixed
100 K), which moves weight between S(0) and the warmer lines.

Usage:
    pytest -m crossval tests/crossval/test_h2_togi_smith2016.py
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.stats import chi2

from tengri.components.molecular.h2 import build_static, h2_log_lums, load_line_data
from tengri.utils.physics_constants import MPC_CM

pytestmark = pytest.mark.crossval

# Table 2, row N5033, columns 2 to 5, in units of 1e-17 W m^-2.
_FLUX = np.array([3.66, 18.20, 6.35, 12.69])
_FLUX_ERR = np.array([0.35, 1.04, 0.31, 1.91])

# Table 1, column 2.
_DISTANCE_MPC = 14.8

# Table 4, columns 2, 3 and 4; the total mass is §4.2.1.
_SLOPE_PAPER = 4.65
_SLOPE_DISPERSION_PAPER = 0.61
_T_LOW_PAPER = 51.0
_WARM_MASS_PAPER = 0.0856 * 1.9e8
_MASS_SCATTER_PAPER_DEX = 0.34

#: Togi & Smith §4.1.1: fixed upper temperature [K].
_T_HIGH = 2000.0

#: Lower edge of the kernel ladder [K]; the window of their M(T > 100 K).
_T_LOW = 100.0

#: H2 density at which every departure coefficient is 1 [log10 cm^-3].
_LOG_DENSITY = 14.0

#: No atomic hydrogen: n(H)/n(H2) = 1e-9.
_LOG_H_RATIO = -9.0

#: LTE ortho-to-para ratio (§3).
_OPR_FRAC = 1.0

#: erg/s to W/m^2 at the galaxy, and Table 2's 1e-17 W m^-2 unit:
#: L * 1e-7 W/erg in W/cm^2 over 4 pi d^2, times 1e4 cm^2/m^2.
_LUM_TO_TABLE_UNITS = 1e-3 / (4.0 * np.pi * (_DISTANCE_MPC * MPC_CM) ** 2) / 1e-17

_STATIC = build_static(load_line_data()[0], load_line_data()[1], t_low=_T_LOW, t_high=_T_HIGH)


def _table_fluxes(log_mass: float, slope: float) -> np.ndarray:
    """Model S(0) to S(3) fluxes in Table 2 units, from the kernel luminosity.

    Parameters
    ----------
    log_mass : float
        log10 of the H2 mass between 100 K and 2000 K [Msun].
    slope : float
        Power-law index n of dN/dT.

    Returns
    -------
    np.ndarray, shape (4,)
        Fluxes of S(0) to S(3) [1e-17 W m^-2].
    """
    log_lum = np.asarray(
        h2_log_lums(log_mass, slope, _LOG_DENSITY, _LOG_H_RATIO, _OPR_FRAC, _STATIC)
    )
    return 10.0 ** log_lum[:4] * _LUM_TO_TABLE_UNITS


@pytest.fixture(scope="module")
def fit() -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares fit of log mass and slope to the four fluxes.

    Returns
    -------
    best : np.ndarray, shape (2,)
        ``[log10 mass, slope]``.
    sigma : np.ndarray, shape (2,)
        1-sigma errors from the covariance ``(J^T J)^-1`` of the residuals
        weighted by the Table 2 flux errors.
    chi2 : float
        ``sum((model - flux)^2 / err^2)`` at the best fit.
    """

    def residual(p: np.ndarray) -> np.ndarray:
        return (_table_fluxes(p[0], p[1]) - _FLUX) / _FLUX_ERR

    result = least_squares(residual, x0=[8.0, 4.5], bounds=([0.0, 1.0], [14.0, 12.0]))
    cov = np.linalg.inv(result.jac.T @ result.jac)
    return result.x, np.sqrt(np.diag(cov)), float(2.0 * result.cost)


@pytest.mark.regression_paper
def test_slope_matches_togi_smith(fit) -> None:
    """The fitted slope agrees with their Table 4 value within the quoted errors.

    Tolerance: their SINGS dispersion on ``n`` (0.61, §4.1.2) combined in
    quadrature with this fit's covariance error, since they quote no
    per-galaxy error on ``n``.
    """
    best, sigma, _ = fit
    slope = float(best[1])
    tolerance = float(np.hypot(sigma[1], _SLOPE_DISPERSION_PAPER))
    assert abs(slope - _SLOPE_PAPER) <= tolerance, (
        f"fitted slope {slope:.3f} vs Togi & Smith {_SLOPE_PAPER} "
        f"(difference {abs(slope - _SLOPE_PAPER):.3f}, tolerance {tolerance:.3f})"
    )


@pytest.mark.regression_paper
def test_warm_mass_matches_togi_smith(fit) -> None:
    """The fitted M(100 K < T < 2000 K) agrees with their warm-gas mass.

    Their warm-gas mass is ``M(T > 100 K)/M_total = 8.56 %`` (Table 4) of the
    ``1.9 x 10^8 Msun`` model mass (§4.2.1). Tolerance: their factor-2.2
    (0.34 dex) mass-recovery scatter (§5) combined in quadrature with this
    fit's covariance error, since they quote no per-galaxy error on the mass.
    """
    best, sigma, _ = fit
    mass = float(10.0 ** best[0])
    offset = abs(float(np.log10(mass / _WARM_MASS_PAPER)))
    tolerance = float(np.hypot(sigma[0], _MASS_SCATTER_PAPER_DEX))  # sigma[0] is in dex
    assert offset <= tolerance, (
        f"fitted mass {mass:.3e} Msun vs Togi & Smith {_WARM_MASS_PAPER:.3e} Msun "
        f"(difference {offset:.3f} dex, tolerance {tolerance:.3f} dex)"
    )


@pytest.mark.regression_paper
def test_fluxes_are_reproduced(fit) -> None:
    """The kernel reproduces all four Table 2 fluxes at the fitted mass and slope.

    Four fluxes minus two fitted parameters leave 2 degrees of freedom. The bound
    is the 99.5 % quantile of chi^2 with 2 dof, computed here rather than quoted;
    Togi & Smith assess their own fits with the same statistic (§4.2.2). This is
    the assertion that a dropped ortho spin degeneracy breaks: with the factor 3
    removed from the ortho ladder the best fit still lands near their slope and
    mass but leaves 8.9 sigma residuals.
    """
    _, _, chi2_fit = fit
    bound = float(chi2.ppf(0.995, 2))
    assert chi2_fit <= bound, f"chi2 {chi2_fit:.2f} over 2 dof exceeds {bound:.2f}"
