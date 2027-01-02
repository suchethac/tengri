# SPDX-License-Identifier: BSD-3-Clause
"""The two-component dust screen is evaluated with the SSP node ages [yr].

A screen whose depth varies continuously with stellar age needs the ages themselves, not
only each node's young fraction. Each test replaces the screen by one that depends on age
and checks the light it lets through, so a call site that drops the ages, or a later step
that rebuilds the stellar light from the young/old pair, changes the answer.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel
from tengri.components.dust.two_component import DustSEDComponent
from tengri.observation.line_measurement import default_line_defs
from tengri.observation.spectral_indices import STANDARD_INDICES

pytestmark = pytest.mark.contract

LYMAN_EDGE_AA = 912.0

TWO_COMPONENT = {
    "type": "two_component",
    "law": "power_law",
    "age_mixture": "per_node",
    "tau_bc": Fixed(1.0),
    "tau_diff": Fixed(0.3),
    "all_params": Fixed(DEFAULT),
}


def _model(ssp, dust, neb="none"):
    neb_group = {"type": neb}
    if neb != "none":
        neb_group |= {"ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)}
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"])),
        sfh={
            "type": "delayed",
            "tau_gyr": Fixed(1.0),
            "log_total_mass": Fixed(10.0),
            "all_params": Fixed(DEFAULT),
        },
        met={"type": "delta", "all_params": Fixed(DEFAULT)},
        dust_attenuation=dust,
        neb=neb_group,
        redshift=Fixed(0.05),
    )


def _age_screen(ages, n_wave):
    """A gray screen that falls smoothly with age [yr], shape (n_age, n_wave)."""
    t = jnp.exp(-((jnp.asarray(ages) / 1.0e9) ** -0.1))
    return jnp.broadcast_to(t[:, None], (t.shape[0], n_wave))


@pytest.mark.parametrize("neb", ["none", "cue"])
def test_per_node_stellar_light_follows_an_age_dependent_screen(monkeypatch, ssp_data_fsps, neb):
    """Redward of the Lyman edge: sum over ages of L(a) T(a), with and without nebular gas."""

    def screen(self, params, wavelength, younger_fraction, ssp_ages_yr, bc, diff):
        return _age_screen(ssp_ages_yr, jnp.shape(wavelength)[0])

    monkeypatch.setattr(DustSEDComponent, "_transmission_from_law_params", screen)
    model = _model(ssp_data_fsps, TWO_COMPONENT, neb)
    derived = model.predict_state({}).derived
    wave = np.asarray(model.predict({}).wave_rest)
    lnu_age = np.asarray(derived["lnu_age"])
    expected = (lnu_age * np.asarray(_age_screen(model.ssp_ages_yr, wave.size))).sum(axis=0)
    red = wave > LYMAN_EDGE_AA
    np.testing.assert_allclose(
        np.asarray(derived["sed_dust_attenuated"])[red], expected[red], rtol=1e-12
    )


@pytest.mark.parametrize("surface", ["indices", "line_fluxes"])
def test_window_tables_pass_the_ages(monkeypatch, ssp_data_fsps, surface):
    """The approximate index and line-flux measurements hand the screen the node ages."""
    original = DustSEDComponent.compute_transmission
    seen = []

    def spy(self, params, wavelength, younger_fraction, ssp_ages_yr):
        seen.append(np.asarray(ssp_ages_yr))
        return original(self, params, wavelength, younger_fraction, ssp_ages_yr)

    monkeypatch.setattr(DustSEDComponent, "compute_transmission", spy)
    model = _model(ssp_data_fsps, TWO_COMPONENT)
    if surface == "indices":
        model.predict_spectral_indices({}, (STANDARD_INDICES["Dn4000"],), approx=True)
    else:
        model.measure_line_fluxes({}, default_line_defs([6564.61]), approx=True)
    assert seen
    for ages in seen:
        np.testing.assert_allclose(ages, np.asarray(model.ssp_ages_yr), rtol=1e-12)
