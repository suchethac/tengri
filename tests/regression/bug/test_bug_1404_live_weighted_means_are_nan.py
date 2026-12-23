# SPDX-License-Identifier: BSD-3-Clause
"""Regression (#1404): the live weighted-mean properties return NaN when empty.

The three live property functions in
``src/tengri/components/stellar/properties.py`` computed

    sum(values * weights) / jnp.maximum(sum(weights), 1e-30)

so an all-zero weight vector returned a plausible number instead of NaN:
0.0 Gyr for the luminosity-weighted age and +1.8477 dex (0 - LOG10_ZSUN)
for the luminosity- and mass-weighted metallicities. They now return NaN,
matching ``compute_mass_weighted_age`` (#1404).

The fix is :func:`tengri.utils.sed_quantities.weighted_mean_or_nan`; the three
properties and the two publish points in ``forward/component_factory.py`` use
it. A population with light is unchanged to round-off.
"""

from __future__ import annotations

import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.properties import (
    _luminosity_weighted_age_gyr_fn,
    _luminosity_weighted_metallicity_fn,
    _mass_weighted_metallicity_fn,
)
from tengri.utils.physics_constants import LOG10_ZSUN

pytestmark = pytest.mark.regression_bug

# Two SSP ages [yr] and one SFH lookback grid [yr], ascending, so
# ``jnp.interp`` (which requires ascending xp) places the metallicity history.
_AGES_YR = jnp.array([1.0e9, 1.0e10])  # two SSP ages
_LBT_YR = jnp.array([0.0, 1.0e9, 2.0e9])
_LOG_Z_ABS = jnp.array([-2.0, -1.5, -1.0])  # absolute log10(Z) on the SFH grid
# Metallicity seen at each SSP age by linear interpolation in lookback time.
_LOG_Z_PER_SSP = jnp.interp(_AGES_YR, _LBT_YR, _LOG_Z_ABS)  # [-1.5, -1.0]


def _state(**derived: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(derived=derived)


def _params() -> types.SimpleNamespace:
    return types.SimpleNamespace()


def _central_fd(f, x: jnp.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Elementwise central finite difference of a scalar function of one array."""
    x = jnp.asarray(x, dtype=float)
    out = np.empty(x.shape, dtype=float)
    for i in range(x.size):
        x_plus = x.at[i].add(eps)
        x_minus = x.at[i].add(-eps)
        out[i] = float(f(x_plus) - f(x_minus)) / (2.0 * eps)
    return out


# Degenerate state: no light in either luminosity channel and no star formation.
_ZERO_STATE = _state(
    L_age=jnp.zeros(2),
    log_L_age=jnp.full(2, -jnp.inf),  # peak-relative weights underflow to 0.0
    ssp_ages_yr=_AGES_YR,
    age_weights=jnp.zeros(2),
    sfh_grid_lbt_yr=_LBT_YR,
    sfr_history=jnp.zeros(3),
    log_metallicity_history=_LOG_Z_ABS,
)


@pytest.mark.regression_bug
def test_zero_weights_return_nan_for_all_three():
    """Zero weight ⇒ undefined ⇒ NaN, never a plausible finite number."""
    assert jnp.isnan(_luminosity_weighted_age_gyr_fn(_ZERO_STATE, _params()))
    assert jnp.isnan(_luminosity_weighted_metallicity_fn(_ZERO_STATE, _params()))
    assert jnp.isnan(_mass_weighted_metallicity_fn(_ZERO_STATE, _params()))


@pytest.mark.regression_bug
def test_two_population_means_match_hand_computed_arithmetic():
    """Live values equal the arithmetic written out with numpy, rtol 1e-12.

    Luminosity weights peak-relative to [1, 4] = [0.25, 1]:
      L-weighted age  = (0.25*1e9 + 1*1e10) / 1.25 / 1e9 = 8.2 Gyr
      L-weighted Z    = (0.25*-1.5 + 1*-1.0) / 1.25 = -1.1 abs ⇒ -1.1 - LOG10_ZSUN dex
    Mass weights bin_mass = [3, 1, 0] (unit bin widths):
      mass-weighted Z = (3*-2.0 + 1*-1.5 + 0*-1.0) / 4 = -1.875 abs ⇒ dex
    """
    l_age_rel = np.array([0.25, 1.0])
    bin_mass_rel = np.array([3.0, 1.0, 0.0])
    log_l_age = np.log10(np.array([1.0, 4.0]))  # peak-relative to [0.25, 1.0]

    # Light state: has luminosity, weights are peak-relative.
    # L_age is non-zero (physical luminosities), log_L_age sets the peak-relative scale.
    light_state = _state(
        L_age=jnp.array([1.0, 4.0]),  # physical luminosities, peak-relative to [1,4]
        log_L_age=jnp.asarray(log_l_age),
        ssp_ages_yr=_AGES_YR,
        age_weights=jnp.ones(2),
        sfh_grid_lbt_yr=_LBT_YR,
        sfr_history=jnp.asarray(bin_mass_rel),
        log_metallicity_history=_LOG_Z_ABS,
    )
    # Heavy state: mass-weighted, bin_mass = [3, 1, 0].
    heavy_state = _state(
        L_age=jnp.ones(2),
        log_L_age=jnp.zeros(2),
        ssp_ages_yr=_AGES_YR,
        age_weights=jnp.ones(2),
        sfh_grid_lbt_yr=_LBT_YR,
        sfr_history=jnp.asarray(bin_mass_rel),
        log_metallicity_history=_LOG_Z_ABS,
    )

    expected_lw_age = float(np.sum(l_age_rel * np.asarray(_AGES_YR)) / np.sum(l_age_rel)) / 1e9
    expected_lw_z = float(np.sum(_LOG_Z_PER_SSP * l_age_rel) / np.sum(l_age_rel)) - LOG10_ZSUN
    expected_mw_z = float(np.sum(_LOG_Z_ABS * bin_mass_rel) / np.sum(bin_mass_rel)) - LOG10_ZSUN

    np.testing.assert_allclose(
        float(_luminosity_weighted_age_gyr_fn(light_state, _params())),
        expected_lw_age,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        float(_luminosity_weighted_metallicity_fn(light_state, _params())),
        expected_lw_z,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        float(_mass_weighted_metallicity_fn(heavy_state, _params())),
        expected_mw_z,
        rtol=1e-12,
    )


@pytest.mark.regression_bug
def test_gradients_match_central_finite_difference():
    """jax.grad w.r.t. the non-zero weights is finite and matches FD, rtol 1e-6."""

    def make_state(log_l_age, sfr_history):
        return _state(
            L_age=jnp.array([1.0, 4.0]),  # physical luminosities
            log_L_age=jnp.asarray(log_l_age),
            ssp_ages_yr=_AGES_YR,
            age_weights=jnp.ones(2),
            sfh_grid_lbt_yr=_LBT_YR,
            sfr_history=jnp.asarray(sfr_history),
            log_metallicity_history=_LOG_Z_ABS,
        )

    def lw_age(log_l_age):
        return _luminosity_weighted_age_gyr_fn(make_state(log_l_age, jnp.ones(3)), _params())

    def lw_met(log_l_age):
        return _luminosity_weighted_metallicity_fn(make_state(log_l_age, jnp.ones(3)), _params())

    g = jax.grad(lw_age)(jnp.array([0.0, np.log10(4.0)]))
    assert jnp.all(jnp.isfinite(g))
    assert np.any(np.asarray(g) != 0.0), (
        "luminosity-weighted age gradient collapsed to zero (#2100)"
    )
    np.testing.assert_allclose(
        np.asarray(g), _central_fd(lw_age, jnp.array([0.0, np.log10(4.0)])), rtol=1e-6
    )

    g = jax.grad(lw_met)(jnp.array([0.0, np.log10(4.0)]))
    assert jnp.all(jnp.isfinite(g))
    assert np.any(np.asarray(g) != 0.0), (
        "luminosity-weighted metallicity gradient collapsed to zero (#2100)"
    )
    np.testing.assert_allclose(
        np.asarray(g), _central_fd(lw_met, jnp.array([0.0, np.log10(4.0)])), rtol=1e-6
    )

    sfr0 = jnp.array([3.0, 1.0, 2.0])

    def mw_met(sfr_history):
        return _mass_weighted_metallicity_fn(
            make_state(jnp.array([1.0, 4.0]), sfr_history), _params()
        )

    g = jax.grad(mw_met)(sfr0)
    assert jnp.all(jnp.isfinite(g))
    assert np.any(np.asarray(g) != 0.0), (
        "mass-weighted metallicity gradient collapsed to zero (#2100)"
    )
    np.testing.assert_allclose(np.asarray(g), _central_fd(mw_met, sfr0), rtol=1e-6)


@pytest.mark.regression_bug
def test_all_zero_weights_do_not_poison_the_gradient():
    """The degenerate branch is a NaN constant and the taken branch divides by
    the dummy 1.0 denominator, so jax.grad at the all-zero point stays finite
    instead of becoming NaN from an unselected ``jnp.where`` branch (#1860).
    """

    def lw_age(log_l_age):
        return _luminosity_weighted_age_gyr_fn(
            _state(
                L_age=jnp.zeros(2),
                log_L_age=jnp.asarray(log_l_age),
                ssp_ages_yr=_AGES_YR,
                age_weights=jnp.ones(2),
                sfh_grid_lbt_yr=_LBT_YR,
                sfr_history=jnp.ones(3),
                log_metallicity_history=_LOG_Z_ABS,
            ),
            _params(),
        )

    def mw_met(sfr_history):
        return _mass_weighted_metallicity_fn(
            _state(
                L_age=jnp.ones(2),
                log_L_age=jnp.zeros(2),
                ssp_ages_yr=_AGES_YR,
                age_weights=jnp.ones(2),
                sfh_grid_lbt_yr=_LBT_YR,
                sfr_history=jnp.asarray(sfr_history),
                log_metallicity_history=_LOG_Z_ABS,
            ),
            _params(),
        )

    g_age = jax.grad(lw_age)(jnp.full(2, -jnp.inf))
    g_met = jax.grad(mw_met)(jnp.zeros(3))
    # The degenerate branch is a constant NaN, so a zero gradient is the right answer.
    # grad-assert: finite-only — the selected branch is constant at the all-zero point
    assert jnp.all(jnp.isfinite(g_age)), f"luminosity-weighted age gradient: {g_age}"
    # grad-assert: finite-only — the selected branch is constant at the all-zero point
    assert jnp.all(jnp.isfinite(g_met)), f"mass-weighted metallicity gradient: {g_met}"
