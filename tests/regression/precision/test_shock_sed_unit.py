# SPDX-License-Identifier: BSD-3-Clause
"""Shock component SED unit conversion in WavePrecomp band-table mode (#1388).

This test exercises the WavePrecomp band-table branch of ShockNebular, which the
forced-consistency test (test_sed_unit_forced_consistency.py) does not reach because
it uses the exact path. Here we build with approx=WavePrecomp() and verify that:

1. The forced SED unit (float32 hat unit) is actually applied.
2. Photometry is unchanged to rtol 1e-12.
3. The shock_phot_lnu_precomp scales correctly by 10**SED_UNIT_LOG10_F32.
4. The band-table branch is really exercised (shock_band_table present in template_data).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Fixed, Observation, Photometry, SEDModel, WavePrecomp, recipes
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]  # may exceed 60 s on cold compile


def test_shock_waveprecomp_sed_unit():
    """WavePrecomp band-table branch: shock SED unit conversion is correct."""
    # Build the model with WavePrecomp approximation (the band-table branch).
    # The recipe also requests WavePrecomp, so pop it and set it explicitly here.
    ssp_data = tengri.load_ssp("fsps_prsc_miles_chabrier")
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    recipe = recipes.star_forming_photometry()
    recipe.pop("approx", None)
    recipe.pop("redshift", None)  # the band table is built at one fixed redshift
    model = SEDModel.build(
        ssp_data=ssp_data,
        observation=obs,
        **recipe,
        shock={"type": "mappings", "frac": 0.1},
        redshift=Fixed(0.1),
        approx=WavePrecomp(),
    )

    # Sample parameters
    params = {
        k: jnp.asarray(float(v), dtype=jnp.float64)
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }

    # Plain run (unit 0.0)
    jax.clear_caches()
    phot_plain = model.predict_photometry(params)
    state_plain = model._predict_state_scaled(params)
    shock_phot_plain = state_plain.derived["shock_phot_lnu_precomp"]

    # Forced unit run (float32 hat unit)
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        state_forced = model._predict_state_scaled(params)
        phot_forced = model.predict_photometry(params)
        shock_phot_forced = state_forced.derived["shock_phot_lnu_precomp"]

    # Not vacuous: the chain really ran in hat units
    assert state_forced.sed_unit_log10 == SED_UNIT_LOG10_F32

    # Photometry matches at rtol 1e-12
    np.testing.assert_allclose(
        phot_forced, phot_plain, rtol=1e-12, err_msg="photometry differs between plain and forced"
    )

    # Shock photometry scales correctly: forced * 10**SED_UNIT_LOG10_F32 == plain
    scale = 10**SED_UNIT_LOG10_F32
    np.testing.assert_allclose(
        shock_phot_forced * scale,
        shock_phot_plain,
        rtol=1e-12,
        err_msg="shock_phot_lnu_precomp scaling is incorrect",
    )

    # Verify the band-table branch is exercised: shock_band_table must be in
    # _template_data_for_jit() (ShockNebular.apply reads it via
    # template_data.get("shock_band_table")).
    jit_data = model._template_data_for_jit()
    assert isinstance(jit_data, dict), "_template_data_for_jit() did not return a dict"
    assert "shock_band_table" in jit_data, (
        "shock_band_table not found in _template_data_for_jit(); "
        "the band-table branch may not be exercised"
    )
