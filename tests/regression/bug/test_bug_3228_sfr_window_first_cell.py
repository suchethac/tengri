# SPDX-License-Identifier: BSD-3-Clause
"""Windowed SFRs count the mass formed since the grid's first node (#3228).

The SFH grid starts at 1 Myr lookback. The published history used to be
rescaled so that its trapezoid from 1 Myr carried the formed mass, which spread
the mass formed in the last 1 Myr over the whole history, and the 10/100 Myr
estimators averaged grid nodes rather than integrating. A constant 1e8 Msun
burst over the last 50 Myr then reported sfr_10myr 2.04 (true 2.0) and a 10 Myr
burst 11.1 (true 10). Both are mass in [0, T] over T, with the history held flat
at its first node back to lookback 0. The SED is unchanged.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed, Parameters, SEDModel
from tengri.components.stellar.sfh.sfr_window import time_weighted_sfr
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.regression_bug

_MASS = 1e8


def _burst(ssp, onset_myr):
    spec = Parameters(
        mean_sfh_type="const",
        sfh_const_start_gyr=Fixed(onset_myr / 1e3),
        sfh_const_end_gyr=Fixed(0.0),
        sfh_const_log_total_mass=Fixed(np.log10(_MASS)),
        met_logzsol=Fixed(-0.3),
        dust_tau_bc=Fixed(0.0),
        dust_tau_diff=Fixed(0.0),
        dust_slope=Fixed(-0.7),
        redshift=Fixed(0.1),
    )
    obs = Observation(photometry=Photometry.from_names(["sdss_r"]))
    return SEDModel(spec, ssp, observation=obs).predict({}).properties


@pytest.mark.parametrize("onset_myr", [5.0, 20.0, 50.0])
def test_constant_burst_windowed_sfr_is_mass_over_window(synthetic_ssp_wide, onset_myr):
    props = _burst(synthetic_ssp_wide, onset_myr)
    in_10 = _MASS * min(onset_myr, 10.0) / onset_myr
    np.testing.assert_allclose(float(props["sfr_10myr"]), in_10 / 1e7, rtol=2e-3)
    np.testing.assert_allclose(float(props["sfr_100myr"]), _MASS / 1e8, rtol=2e-3)


def test_window_counts_the_first_cell_and_the_partial_edge():
    """A flat history returns its level; a window inside the first cell returns sfr[0]."""
    t = jnp.asarray(np.geomspace(1e6, 1e10, 200))
    flat = jnp.full(t.shape, 3.0)
    np.testing.assert_allclose(float(time_weighted_sfr(flat, t, 1e7)), 3.0, rtol=1e-12)
    np.testing.assert_allclose(float(time_weighted_sfr(flat, t, 1e8)), 3.0, rtol=1e-12)
    ramp = jnp.linspace(5.0, 1.0, t.shape[0])
    np.testing.assert_allclose(float(time_weighted_sfr(ramp, t, 5e5)), 5.0, rtol=1e-12)


def test_window_is_the_integral_of_a_linear_history():
    """SFR = 2 + t/1e7 [Msun/yr], flat below 1 Myr: the 10 Myr mean is 2.505 exactly.

    (2.1 * 1e6 + 2 * 9e6 + (1e14 - 1e12) / 2e7) / 1e7 = 2.505. A node average does not
    give this on a log-spaced grid.
    """
    t = jnp.asarray(np.geomspace(1e6, 1e10, 200))
    sfr = 2.0 + t / 1e7
    np.testing.assert_allclose(float(time_weighted_sfr(sfr, t, 1e7)), 2.505, rtol=2e-3)
