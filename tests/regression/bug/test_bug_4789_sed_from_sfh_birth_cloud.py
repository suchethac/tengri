# SPDX-License-Identifier: BSD-3-Clause
"""``sed_from_sfh`` screens the stars younger than 10 Myr with the birth-cloud dust.

The screen takes the fraction of each age node's stars that still sit in their birth
clouds. It was handed the node ages in years instead, and a fraction of 1e10 turned
the dusty spectrum negative.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.analysis.simulate import sed_from_sfh
from tengri.components.dust.attenuation import two_component_dust
from tengri.components.stellar.component import tabulated_history_younger_fraction
from tengri.components.stellar.sps.dsps_wrapper import SSPData

pytestmark = pytest.mark.regression_bug

_T = np.linspace(0.05, 13.7, 2000)
_LAW = "power_law"


@pytest.fixture(scope="module")
def ssp():
    """A small SSP grid, flat in time, covering 1 Myr to 12.6 Gyr."""
    wave = jnp.logspace(3.0, 5.0, 200)
    flux = jnp.broadcast_to((5000.0 / wave) ** 2, (2, 25, 200))
    return SSPData(
        ssp_wave=wave,
        ssp_flux=flux,
        ssp_lg_age_gyr=jnp.linspace(-3.0, 1.1, 25),
        ssp_lgmet=jnp.array([-2.65, -1.3]),
    )


def _sed(sfr, ssp, t=_T, **dust):
    out = sed_from_sfh(
        jnp.asarray(t),
        jnp.asarray(sfr),
        ssp,
        log_z=0.0,
        t_obs_gyr=float(t[-1]),
        dust_law=_LAW,
        **dust,
    )
    return np.asarray(out["sed"])


@pytest.mark.parametrize("tau_diff", [0.0, 0.5])
def test_dusty_spectrum_is_positive_and_below_the_dust_free_one(ssp, tau_diff):
    """A constant SFH keeps positive light under birth-cloud dust, and loses some."""
    sfr = np.ones_like(_T)
    free = _sed(sfr, ssp)
    dusty = _sed(sfr, ssp, dust_tau_bc=1.0, dust_tau_diff=tau_diff)
    assert np.all(dusty > 0.0)
    assert np.all(dusty < free)


def test_birth_clouds_leave_old_stars_alone(ssp):
    """With no star formation in the last Gyr, birth-cloud dust changes nothing."""
    sfr = np.where(_T > 12.7, 0.0, 1.0)
    np.testing.assert_allclose(_sed(sfr, ssp, dust_tau_bc=1.0), _sed(sfr, ssp), rtol=1e-12)


def test_birth_clouds_screen_young_stars_completely(ssp):
    """Stars all younger than 10 Myr sit behind the whole birth-cloud screen."""
    t = np.linspace(13.7 - 5.0e-3, 13.7, 50)
    sfr = np.ones_like(t)
    screen = two_component_dust(
        ssp.ssp_wave, jnp.ones(1), tau_v1=1.0, tau_v2=0.0, law_bc=_LAW, law_diff=_LAW
    )[0]
    np.testing.assert_allclose(
        _sed(sfr, ssp, t=t, dust_tau_bc=1.0),
        _sed(sfr, ssp, t=t) * np.asarray(screen),
        rtol=1e-10,
    )


def test_young_fraction_integrates_to_the_mass_formed_in_10_myr(ssp):
    """Constant SFR: the screened mass is 10 Myr over the whole duration."""
    sfr = jnp.ones_like(jnp.asarray(_T))
    young = tabulated_history_younger_fraction(
        jnp.asarray(_T), sfr, ssp.ssp_lg_age_gyr, _T[-1], 1.0e7
    )
    out = sed_from_sfh(jnp.asarray(_T), sfr, ssp, log_z=0.0, t_obs_gyr=float(_T[-1]))
    share = float(jnp.sum(out["weights"] * young) / jnp.sum(out["weights"]))
    assert share == pytest.approx(1.0e7 / ((_T[-1] - _T[0]) * 1.0e9), rel=1e-3)
