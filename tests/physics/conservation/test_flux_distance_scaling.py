# SPDX-License-Identifier: BSD-3-Clause
"""Flux-luminosity closure of the full forward model at two redshifts.

The observed flux density is the rest-frame luminosity density times
(1+z) / (4 pi d_L^2), integrated over the same range of frequency. The
spectrum accessor, the observed-frame SED accessor and the rest-frame SED
accessor must agree on this, and a stellar population's photometry scales
exactly with its stellar mass.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, SEDModel, Spectroscopy, Uniform
from tengri.cosmology import luminosity_distance
from tengri.observation.photometry_config import Photometry
from tengri.utils.physics_constants import C_AA

pytestmark = pytest.mark.conservation

_REDSHIFTS = (0.5, 2.0)
_FILTERS = ["sdss_g", "sdss_r", "sdss_i"]
# Build-time observed grid. Used directly by the spectrum and SED accessors.
_WAVE_OBS_BUILD = np.geomspace(3000.0, 20000.0, 400)
# Rest-frame range of the bolometric closure. The observed range is this range
# times (1+z), so both sides integrate over the same physical emission.
_REST_RANGE = (1000.0, 30000.0)
_N_QUAD = 20000
_MASS_REF = 10.5


@pytest.fixture(scope="module", params=_REDSHIFTS)
def built(request, ssp_data_fsps):
    """One stellar-only model per redshift: no dust, no nebula, no IGM, exact path."""
    z = request.param
    model = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(
            photometry=Photometry.from_names(_FILTERS),
            spectroscopy=Spectroscopy(wave_obs=_WAVE_OBS_BUILD, resolution=None, resample="point"),
        ),
        sfh={
            "type": "dpl",
            "log_total_mass": Uniform(9.0, 12.0),
            "all_params": Fixed(DEFAULT),
        },
        dust_attenuation={"type": "none"},
        dust_emission={"type": "none"},
        neb={"type": "none"},
        igm={"type": "none"},
        redshift=Fixed(z),
    )
    return model, {"sfh_dpl_log_total_mass": _MASS_REF}, z


def _dimming(z: float) -> float:
    """Return (1+z) / (4 pi d_L^2) with d_L [cm] from tengri's cosmology."""
    dl_cm = float(np.asarray(luminosity_distance(z)))
    return (1.0 + z) / (4.0 * np.pi * dl_cm**2)


def test_spectrum_is_obs_sed_times_dimming(built):
    """F_nu from ``spectrum()`` equals L_nu from ``obs_sed()`` times (1+z)/(4 pi d_L^2).

    Both accessors sample the same observed-frame grid with no instrument kernel,
    so the only difference left is the cosmological projection, which is the
    statement under test. The residual is float64 interpolation round-off.
    """
    model, params, z = built
    assert float(np.asarray(model._get_redshift(params))) == pytest.approx(z)
    pred = model.predict(params)

    flux = np.asarray(pred.spectrum())
    lum = np.asarray(pred.obs_sed(_WAVE_OBS_BUILD))
    assert np.all(np.isfinite(flux)) and np.all(flux > 0.0)
    np.testing.assert_allclose(flux, lum * _dimming(z), rtol=1e-6, atol=0.0)


def test_bolometric_flux_closure_with_one_plus_z(built):
    """Integrating F_nu over observed frequency gives L_bol / (4 pi d_L^2).

    Over a rest range [lo, hi] the observed range is [lo(1+z), hi(1+z)]. The
    (1+z) of the flux density cancels the 1/(1+z) of d(nu_obs) = d(nu_rest)/(1+z),
    so the identity has no free factor. A missing or doubled (1+z) fails it.
    """
    model, params, z = built
    pred = model.predict(params)
    lo, hi = _REST_RANGE

    wave_rest = np.geomspace(lo, hi, _N_QUAD)
    nu_rest = C_AA / wave_rest
    lum = np.asarray(pred.rest_sed(wave_rest))
    l_bol = np.trapezoid(lum[::-1], nu_rest[::-1])

    wave_obs = wave_rest * (1.0 + z)
    nu_obs = C_AA / wave_obs
    flux = np.asarray(pred.spectrum(wave_obs))
    f_bol = np.trapezoid(flux[::-1], nu_obs[::-1])

    dl_cm = float(np.asarray(luminosity_distance(z)))
    assert l_bol > 0.0 and f_bol > 0.0
    np.testing.assert_allclose(f_bol, l_bol / (4.0 * np.pi * dl_cm**2), rtol=1e-4, atol=0.0)


def test_one_dex_of_mass_multiplies_every_band_by_ten(built):
    """Raising log_total_mass by 1 dex multiplies F_nu by exactly 10 in every band.

    Stellar mass sets the normalization of the star formation history and
    nothing else in a stellar-only model, so the photometry is linear in M_*.
    """
    model, _, _ = built
    low = np.asarray(model.predict({"sfh_dpl_log_total_mass": _MASS_REF}).photometry())
    high = np.asarray(model.predict({"sfh_dpl_log_total_mass": _MASS_REF + 1.0}).photometry())
    assert np.all(low > 0.0)
    np.testing.assert_allclose(high / low, 10.0, rtol=1e-9, atol=0.0)
