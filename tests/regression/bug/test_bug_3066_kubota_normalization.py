# SPDX-License-Identifier: BSD-3-Clause
"""The Kubota & Done disc puts exactly the power it is given into each zone.

Checks:
1. Corona power normalization: the integrated corona luminosity matches
   corona_fraction * 10**agn_log_lbol * L_sun.
2. Warm zone nthcomp template normalization: trapezoidal integral is grid-independent.
3. Stefan-Boltzmann constant: _SIGMA_SB == pi * _BNU_BOL_PER_T4.

Checks 1 and 2 skip when the nthcomp template file is missing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tengri.components.agn import disc as disc_module
from tengri.components.agn._nthcomp import (
    _TABLE_AVAILABLE as _NTHCOMP_TABLE_AVAILABLE,
    nthcomp_lnu_interp as _nthcomp_lnu_interp,
    nthcomp_norm_grid as _nthcomp_norm_grid,
)
from tengri.utils.grid_interp import loglog_integral
from tengri.utils.physics_constants import L_SUN as _L_SUN_ERG

pytestmark = pytest.mark.regression_bug


def test_corona_normalization():
    """Corona power normalization: integrated corona = corona_fraction * 10**agn_log_lbol * L_sun.

    Verifies that the loglog_integral of the corona spectrum over a frequency grid
    equals corona_fraction * 10**agn_log_lbol * L_sun within rtol 5e-6.
    The corona is floored at 1e-300 before integration.
    """
    if not _NTHCOMP_TABLE_AVAILABLE:
        pytest.skip("nthcomp templates absent — run scripts/build_nthcomp_templates.py")

    # A steep warm zone at low accretion rate, where the corona's share is largest
    agn_log_mbh = 10.0
    agn_log_ledd = -2.0
    agn_a_spin = 0.998
    agn_gamma_warm = 3.0
    # agn_log_lbol = 8 + log10(L_Edd of 1 Msun in Lsun) = 8 + log10(_L_EDD_1MSUN_LSUN)
    agn_log_lbol = 8.0 + math.log10(disc_module._L_EDD_1MSUN_LSUN)

    # Build wavelength grid: c/nu for nu = geomspace(2.418e10, 2.418e21, 40001)
    # c in angstrom/s = 2.99792458e18, giving wavelength in angstrom
    nu_grid = np.geomspace(2.418e10, 2.418e21, 40001)
    wave_grid = 2.99792458e18 / nu_grid  # [Angstrom]

    # Call kubota_done_disc_split
    result = disc_module.kubota_done_disc_split(
        wave_grid,
        agn_log_lbol=agn_log_lbol,
        agn_log_mbh=agn_log_mbh,
        agn_log_ledd=agn_log_ledd,
        agn_a_spin=agn_a_spin,
        agn_gamma_warm=agn_gamma_warm,
        return_components=True,
    )

    # unpack: (l_nu_total, l_nu_disc, l_nu_hot, corona_fraction)
    _, _, l_nu_hot, corona_fraction = result

    # Floor the corona at 1e-300 before the integral
    l_nu_hot_floored = np.maximum(l_nu_hot, 1e-300)

    # Compute loglog_integral of the corona
    integral = float(loglog_integral(nu_grid, l_nu_hot_floored))

    # Expected: corona_fraction * 10**agn_log_lbol * L_sun
    expected = corona_fraction * (10.0**agn_log_lbol) * _L_SUN_ERG

    # Check within rtol 5e-6
    rel_error = abs(integral - expected) / expected
    assert rel_error < 5e-6, (
        f"Corona normalization failed: integral={integral}, expected={expected}, "
        f"rel_error={rel_error}"
    )


def test_warm_zone_normalization():
    """Warm zone nthcomp template normalization: trapezoid is grid-independent.

    For gamma in (2.1, 2.9), kTe in (0.12, 0.4), kTbb in (3e-4, 2e-2) keV,
    the trapezoid of nthcomp_lnu_interp on nthcomp_norm_grid() equals the
    trapezoid on the sorted union of that grid and geomspace(first, last, 200001),
    within rtol 1e-12.
    """
    if not _NTHCOMP_TABLE_AVAILABLE:
        pytest.skip("nthcomp templates absent — run scripts/build_nthcomp_templates.py")

    # Get the template's own frequency nodes
    norm_grid = _nthcomp_norm_grid()

    # Parameters to test
    gammas = [2.1, 2.9]
    kTes = [0.12, 0.4]
    kTbbs = [3e-4, 2e-2]

    for gamma in gammas:
        for kTe in kTes:
            for kTbb in kTbbs:
                # Evaluate nthcomp_lnu_interp on the norm grid
                nu_norm = norm_grid
                lnu_on_grid = _nthcomp_lnu_interp(nu_norm, gamma=gamma, kTe_keV=kTe, kTbb_keV=kTbb)

                # Trapezoid on the norm grid
                trap_norm = float(np.trapezoid(lnu_on_grid, nu_norm))

                # Sorted union of the norm grid and geomspace(first, last, 200001)
                nu_union = np.sort(
                    np.unique(
                        np.concatenate(
                            [norm_grid, np.geomspace(norm_grid[0], norm_grid[-1], 200001)]
                        )
                    )
                )
                lnu_on_union = _nthcomp_lnu_interp(
                    nu_union, gamma=gamma, kTe_keV=kTe, kTbb_keV=kTbb
                )
                trap_union = float(np.trapezoid(lnu_on_union, nu_union))

                # Check relative tolerance
                rel_error = abs(trap_norm - trap_union) / max(trap_norm, trap_union)
                assert rel_error < 1e-12, (
                    f"Warm zone normalization failed for gamma={gamma}, kTe={kTe}, "
                    f"kTbb={kTbb}: trap_norm={trap_norm}, trap_union={trap_union}, "
                    f"rel_error={rel_error}"
                )


def test_sigma_constancy():
    """Stefan-Boltzmann constant: _SIGMA_SB == pi * _BNU_BOL_PER_T4.

    Verifies that _SIGMA_SB equals pi * _BNU_BOL_PER_T4 within rtol 1e-15.
    """
    from tengri.components.agn.disc import _BNU_BOL_PER_T4, _SIGMA_SB

    expected = math.pi * _BNU_BOL_PER_T4
    rel_error = abs(_SIGMA_SB - expected) / max(_SIGMA_SB, expected)
    assert rel_error < 1e-15, (
        f"Sigma constant failed: _SIGMA_SB={_SIGMA_SB}, pi*_BNU_BOL_PER_T4={expected}, "
        f"rel_error={rel_error}"
    )
