# SPDX-License-Identifier: BSD-3-Clause
"""#3661: table SFH mass below the youngest SSP age is conserved."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.stellar.component import _age_weights_cic, _cic_integrand, _tabulated_sfh

pytestmark = [pytest.mark.regression_bug, pytest.mark.contract]


@pytest.mark.parametrize("burst_end_yr", [3e4, 1e5])
def test_table_burst_inside_young_sliver_conserves_mass_and_gradient(burst_end_yr):
    """A constant-SFR table burst under age0 integrates to SFR times duration."""
    ssp_ages_yr = jnp.array([3.16227766e5, 1e6, 1e7, 1e8])
    t_obs_gyr = 13.0

    def formed_mass(amplitude):
        params = {
            "sfh_t_gyr": jnp.array([t_obs_gyr - burst_end_yr / 1e9, t_obs_gyr]),
            "sfh_sfr": jnp.array([amplitude, amplitude]),
        }
        sfh_fn, tab_lbt_yr, _ = _tabulated_sfh(params, t_obs_gyr)
        age_yr, sfr = _cic_integrand(ssp_ages_yr, sfh_fn, {}, None, tab_lbt_yr, t_obs_gyr)
        return _age_weights_cic(age_yr, sfr, ssp_ages_yr, t_obs_gyr)[1]

    mass = formed_mass(1.0)
    gradient = jax.grad(formed_mass)(1.0)
    assert np.isfinite(float(mass))
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(float(mass), burst_end_yr, rtol=2e-5)
    np.testing.assert_allclose(float(gradient), burst_end_yr, rtol=2e-5)
