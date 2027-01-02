# SPDX-License-Identifier: BSD-3-Clause
"""Composite Cue's dust heating is computed exactly, not read off the grid's tau table (#3673).

The composite grid stands for one fixed-shape history (#4569), so a runtime history
table is refused at build.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.components.stellar.sps.dsps_wrapper import with_flux
from tengri.config.exceptions import PrecomputeRefusal
from tengri.forward.precompute_report import precompute_engagement_report

pytestmark = pytest.mark.regression_bug

Z = 0.15
LINES = (4862.68, 5008.24, 6564.61, 6585.27)
#: A fixed-shape history, the only kind a composite grid can stand for.
FIXED_SFH = {"type": "dpl", "all_params": Fixed(DEFAULT)}


@pytest.fixture(scope="module")
def age_dependent_ssp(synthetic_ssp_wide_physical):
    ssp = synthetic_ssp_wide_physical
    wave = ssp.ssp_wave
    young = ssp.ssp_lg_age_gyr[:, None] < np.log10(0.03)
    temperature = jnp.where(young, 40_000.0, 100_000.0)
    exponent = 1.4387769e8 / temperature
    shape = (900.0 / wave) ** 3 * jnp.expm1(exponent / 900.0) / jnp.expm1(exponent / wave)
    ionizing_flux = shape * jnp.where(young, 400.0, 1.0)
    return with_flux(ssp, ssp.ssp_flux * jnp.where(wave < 912.0, ionizing_flux, 1.0))


@pytest.mark.parametrize("screen", ["single_component", "two_component"])
def test_composite_grid_keeps_nebular_bands_and_uses_exact_heating(age_dependent_ssp, screen):
    two = screen == "two_component"
    tau_name = "dust_tau_diff" if two else "dust_tau_v"
    exact = SEDModel.build(
        ssp_data=age_dependent_ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "wise_w3"])),
        approx=WavePrecomp(),
        sfh=FIXED_SFH,
        dust_attenuation={
            "type": screen,
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            **(
                {"tau_bc": 8.0 / 23.0, "tau_diff": Uniform(0.0, 3.0)}
                if two
                else {"tau_v": Uniform(0.0, 3.0)}
            ),
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(Z),
        met={"type": "delta", "logzsol": -0.2, "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
    )
    fast = exact.with_approx((WavePrecomp(), FeaturePrecomp(lines=list(LINES), n_grid=4)))

    def heating(model, tau):
        return model.predict_state({tau_name: tau}, observables_only=True).derived[
            "log_L_absorbed"
        ]

    exact_heating = jax.jit(jax.value_and_grad(lambda tau: heating(exact, tau)))
    fast_heating = jax.jit(jax.value_and_grad(lambda tau: heating(fast, tau)))
    for tau in (45.0 / 23.0, 1.91):
        expected, slope = exact_heating(tau)
        absorbed, grad = fast_heating(tau)
        np.testing.assert_allclose(absorbed, expected, atol=1e-10, rtol=0)
        assert np.isfinite(grad) and grad > 0
        np.testing.assert_allclose(grad, slope, atol=0, rtol=1e-8)

    params = {tau_name: 45.0 / 23.0}
    state = fast.predict_state(params, observables_only=True).derived
    assert state.nebular_eb_absorbed_per_qh_grid_precomp is None
    assert np.all(np.asarray(state.nebular_phot_lnu_subband_screened_precomp).sum(-1) > 0)
    assert np.all(np.asarray(state.nebular_restband_lnu_attenuated_precomp) > 0)
    if not two:
        assert not np.any(state.sed_nebular)  # The IGM uses the band chunks, not the heating SED.
    assert state.log_line_lums is None
    assert np.all(np.asarray(fast.predict_line_fluxes(params, target_wavelengths=LINES)) > 0)
    report = precompute_engagement_report(fast)
    assert report.energy_balance_lut.state == "engaged"
    assert report.feature_precomp.state == "engaged"
    channel = report.state_of("nebular.energy_balance")
    assert channel.state == "declined"
    assert "exact" in channel.reason and "constant-SFR stand-in" in channel.reason
    assert channel.reason in report.summary_text()


def test_composite_grid_refuses_a_history_table(age_dependent_ssp):
    """A runtime history table cannot be represented by the composite grid (#4569)."""
    exact = SEDModel.build(
        ssp_data=age_dependent_ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "wise_w3"])),
        approx=WavePrecomp(),
        sfh={"type": "table"},
        redshift=Fixed(Z),
        met={"type": "delta", "logzsol": -0.2, "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
    )
    with pytest.raises(PrecomputeRefusal, match="runtime table"):
        exact.with_approx((WavePrecomp(), FeaturePrecomp(lines=list(LINES), n_grid=4)))
