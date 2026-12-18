# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the silicate transmission of mid-infrared lines (#4001).

A line at wavelength lambda crosses silicate dust of 9.7 um optical depth ``tau_si``.
With t = k_ratio * tau_si and k_ratio = k(lambda) / k(9.7 um) from the Gordon et al.
(2023) curve at R(V) = 3.1, the transmitted fraction is exp(-t) for a foreground
screen and (1 - exp(-t)) / t for emitters mixed uniformly with the dust.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tengri.components.molecular.silicate import H2_K_RATIO, silicate_log_transmission
from tengri.config.exceptions import ConfigError

LN10 = float(np.log(10.0))

#: H2 S(0) ... S(7) wavelengths [um].
H2_WAVE_UM = np.array([28.21884, 17.03485, 12.27861, 9.66491, 8.02504, 6.90951, 6.10856, 5.51118])

K_RATIO_REF = np.array([0.3781, 0.4763, 0.4279, 0.9928, 0.3668, 0.3057, 0.3115, 0.3241])
SCREEN_TAU1_REF = np.array([0.6852, 0.6211, 0.6519, 0.3705, 0.6929, 0.7366, 0.7323, 0.7232])
MIXED_TAU1_REF = np.array([0.8326, 0.7956, 0.8136, 0.6340, 0.8371, 0.8616, 0.8592, 0.8541])
SCREEN_TAU3_REF = np.array([0.3216, 0.2396, 0.2770, 0.0509, 0.3327, 0.3997, 0.3928, 0.3782])
MIXED_TAU3_REF = np.array([0.5980, 0.5322, 0.5632, 0.3187, 0.6064, 0.6546, 0.6498, 0.6395])


@pytest.mark.regression_paper
def test_h2_k_ratio_matches_gordon23():
    """H2_K_RATIO is k(lambda) / k(9.7 um) of G23(R_V = 3.1) to rtol 1e-4.

    Reference: Gordon et al. (2023), ApJ 950, 86, as evaluated by ``dust_extinction``.
    The ratio is also pinned to the reference row to 2e-4 absolute.
    """
    pytest.importorskip("dust_extinction")
    import astropy.units as u
    from dust_extinction.parameter_averages import G23

    m = G23(Rv=3.1)
    expected = np.asarray(m(H2_WAVE_UM * u.micron)) / float(m(9.7 * u.micron))
    assert_allclose(H2_K_RATIO, expected, rtol=1e-4, atol=0.0)
    assert_allclose(H2_K_RATIO, K_RATIO_REF, rtol=0.0, atol=2e-4)


@pytest.mark.regression_paper
@pytest.mark.parametrize(
    ("geometry", "tau", "reference"),
    [
        ("screen", 1.0, SCREEN_TAU1_REF),
        ("mixed", 1.0, MIXED_TAU1_REF),
        ("screen", 3.0, SCREEN_TAU3_REF),
        ("mixed", 3.0, MIXED_TAU3_REF),
    ],
)
def test_transmitted_fraction_tables(geometry, tau, reference):
    """10**log_transmission for H2 S(0)...S(7) matches the reference table to 2e-4.

    Closed forms: exp(-t) (screen) and (1 - exp(-t)) / t (mixed), t = k_ratio * tau_si.
    """
    log_t = silicate_log_transmission(tau, H2_K_RATIO, geometry)
    assert_allclose(10.0 ** np.asarray(log_t), reference, rtol=0.0, atol=2e-4)


@pytest.mark.limit
@pytest.mark.parametrize("geometry", ["screen", "mixed"])
def test_zero_optical_depth_transmits_everything(geometry):
    """tau_si = 0 gives log10 transmission exactly 0 for every line."""
    log_t = np.asarray(silicate_log_transmission(0.0, H2_K_RATIO, geometry))
    assert np.all(log_t == 0.0)


@pytest.mark.gradient
@pytest.mark.parametrize(("geometry", "slope"), [("screen", 1.0), ("mixed", 0.5)])
def test_gradient_at_zero_optical_depth(geometry, slope):
    """d log10(T) / d tau_si at tau_si = 0 is -k / ln10 (screen), -k / (2 ln10) (mixed).

    The mixed form is 0/0 at t = 0; its series branch must keep the gradient finite.
    """
    grad = jax.vmap(jax.grad(silicate_log_transmission), in_axes=(None, 0, None))
    g = np.asarray(grad(0.0, jnp.asarray(H2_K_RATIO), geometry))
    assert np.all(np.isfinite(g)) and np.all(g != 0.0)
    assert_allclose(g, -slope * H2_K_RATIO / LN10, rtol=1e-12)


@pytest.mark.limit
def test_mixed_is_continuous_at_series_switch():
    """The mixed branch is continuous across t = 1e-3 to 1e-6 in float64."""
    t_switch = 1e-3
    below = silicate_log_transmission(float(np.nextafter(t_switch, 0.0)), 1.0, "mixed")
    above = silicate_log_transmission(t_switch, 1.0, "mixed")
    exact = np.log10(-np.expm1(-t_switch) / t_switch)
    assert abs(float(below) - float(above)) < 1e-6
    assert abs(float(below) - exact) < 1e-6


@pytest.mark.gradient
@pytest.mark.parametrize("geometry", ["screen", "mixed"])
@pytest.mark.parametrize("tau", [0.0, 1.0])
def test_float32_value_and_gradient(geometry, tau):
    """In float32 the value and the gradient w.r.t. tau_si are finite and non-zero."""
    log_t64 = np.asarray(silicate_log_transmission(tau, H2_K_RATIO, geometry))
    with jax.enable_x64(False):
        k32 = jnp.asarray(H2_K_RATIO, dtype=jnp.float32)
        tau32 = jnp.asarray(tau, dtype=jnp.float32)
        log_t = silicate_log_transmission(tau32, k32, geometry)
        g = jax.vmap(jax.grad(silicate_log_transmission), in_axes=(None, 0, None))(
            tau32, k32, geometry
        )
        assert log_t.dtype == jnp.float32
        log_t, g = np.asarray(log_t), np.asarray(g)
    assert np.all(np.isfinite(log_t))
    assert np.all(np.isfinite(g)) and np.all(g != 0.0)
    assert_allclose(log_t, log_t64, rtol=0.0, atol=1e-6)


@pytest.mark.contract
def test_unknown_geometry_raises_and_names_valid_ones():
    """A geometry other than 'screen' or 'mixed' raises ConfigError naming both."""
    with pytest.raises(ConfigError, match=r"screen.*mixed|mixed.*screen") as exc:
        silicate_log_transmission(1.0, H2_K_RATIO, "slab")
    assert "slab" in str(exc.value)
