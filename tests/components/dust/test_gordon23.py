# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the Gordon et al. (2023) Milky Way extinction curve, ``gordon23``.

Gordon et al. (2023), ApJ 950, 86, doi:10.3847/1538-4357/accb59: the R(V)-dependent
Milky Way extinction relationship from 912 A to 32 um. tengri registers R(V) = 3.1,
repackaged from ``dust_extinction.parameter_averages.G23`` and normalized to
k(5500 A) = 1.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

pytest.importorskip("dust_extinction")

import astropy.units as u
from dust_extinction.parameter_averages import G23

from tengri.components.dust.attenuation import DUST_LAWS, gordon23

V_BAND_UM = 0.55


def _reference_k(wave_um: np.ndarray) -> np.ndarray:
    """Package G23(R_V = 3.1) curve at ``wave_um`` [um], normalized to k(5500 A) = 1."""
    m = G23(Rv=3.1)
    return np.asarray(m(wave_um * u.micron), dtype=np.float64) / float(m(V_BAND_UM * u.micron))


@pytest.mark.regression_paper
def test_matches_package_at_200_wavelengths():
    """gordon23 reproduces G23(R_V = 3.1) at 200 wavelengths, 0.1 to 30 um, to rtol 1e-4.

    Reference: Gordon et al. (2023), ApJ 950, 86, as evaluated by ``dust_extinction``.
    The grid includes 9.665 um, the H2 S(3) line, inside the 9.7 um silicate feature.
    """
    wave_um = np.unique(np.concatenate([np.geomspace(0.1, 30.0, 199), [9.665]]))
    assert wave_um.size == 200
    k = np.asarray(gordon23(jnp.asarray(wave_um * 1e4)))
    assert_allclose(k, _reference_k(wave_um), rtol=1e-4)


@pytest.mark.regression_paper
def test_silicate_feature_at_9_665_um():
    """k at 9.665 um agrees with the package to rtol 1e-4.

    Sampling the model uniformly in wavenumber puts 1.0 % error here: the grid is too
    coarse at 10 um. Tolerance 1e-4 relative.
    """
    k = float(gordon23(jnp.asarray([9.665e4]))[0])
    expected = float(_reference_k(np.array([9.665]))[0])
    assert abs(k / expected - 1.0) < 1e-4


@pytest.mark.regression_paper
def test_v_band_normalization():
    """k(5500 A) = 1 to 1e-6."""
    assert_allclose(float(gordon23(jnp.asarray([5500.0]))[0]), 1.0, atol=1e-6)


@pytest.mark.limit
def test_edge_values_held_outside_model_range():
    """Outside 0.0912 to 32 um the end value is held, not extrapolated.

    The package is defined on 912 A to 32 um. Past either end the law returns the end
    value, so a spectrum redder than 32 um or bluer than 912 A is attenuated by a
    constant rather than by an extrapolation the source does not support.
    """
    m = G23(Rv=3.1)
    x_min, x_max = m.x_range
    k_v = float(m(V_BAND_UM * u.micron))
    k_blue = float(m(x_max / u.micron)) / k_v
    k_red = float(m(x_min / u.micron)) / k_v

    k = np.asarray(gordon23(jnp.asarray([1.0, 500.0, 912.0, 32.0e4, 40.0e4, 1.0e6])))
    assert_allclose(k[:2], k_blue, rtol=1e-4)
    assert_allclose(k[2], k_blue, rtol=1e-4)
    assert_allclose(k[3], k_red, rtol=1e-4)
    assert_allclose(k[4:], k_red, rtol=1e-4)


@pytest.mark.contract
def test_registered_and_resolvable():
    """gordon23 is in the dust-law registry and resolves to the same callable."""
    from tengri.components.dust.laws._registry import resolve_dust_law

    assert "gordon23" in DUST_LAWS
    assert resolve_dust_law("gordon23") is DUST_LAWS["gordon23"]
