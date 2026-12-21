# SPDX-License-Identifier: BSD-3-Clause
"""Nebular grid L_nu is formed directly in float32 hat units (#1388)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import FeaturePrecomp, Observation, Photometry, SEDModel, WavePrecomp, recipes
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]
BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
LNU_KEYS = (
    "nebular_phot_lnu_precomp",
    "nebular_phot_lnu_lines_precomp",
    "nebular_phot_lnu_cont_precomp",
    "nebular_phot_lnu_subband_precomp",
    "nebular_restband_lnu_precomp",
    "nebular_restband_lnu_subband_precomp",
    "nebular_spec_lnu_precomp",
)


def _model():
    # Use a fixed redshift so the grid path engages (free redshift refuses the per-age grid)
    base_config = recipes.star_forming_photometry()
    base_config["redshift"] = 0.1  # fixed, not FREE
    model = SEDModel.build(
        ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **{**base_config, "approx": (WavePrecomp(), FeaturePrecomp())},
    )
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    return model, params


def test_grid_forced_unit_matches_physical_photometry_and_derived_lnu():
    model, params = _model()
    plain_state = model.predict_state(params)
    # Verify the grid path engages: the nebular component has a grid_table
    chain = model._cached_component_chain
    nebular_comp = next((c for c in chain if c.__class__.__name__.startswith("Nebular")), None)
    assert nebular_comp is not None
    assert getattr(nebular_comp, "grid_table", None) is not None
    plain = {
        k: np.asarray(v) for k, v in plain_state.derived.items() if k in LNU_KEYS and v is not None
    }
    plain_phot = np.asarray(model.predict_photometry(params))
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        forced_state = model.predict_state(params)
        forced_phot = np.asarray(model.predict_photometry(params))
    assert forced_state.sed_unit_log10 == SED_UNIT_LOG10_F32
    np.testing.assert_allclose(forced_phot * 2**100, plain_phot, rtol=1e-12, atol=0)
    for key, value in plain.items():
        np.testing.assert_allclose(
            np.asarray(forced_state.derived[key]) * 2**100, value, rtol=1e-12, atol=0, err_msg=key
        )


def test_grid_float32_photometry_agrees_with_float64():
    model, params = _model()
    with jax.enable_x64(False):
        f32 = np.asarray(model.predict_photometry(params), dtype=np.float64)
    f64 = np.asarray(model.predict_photometry(params), dtype=np.float64)
    per_band = np.abs(f32 - f64) / np.maximum(np.abs(f64), np.finfo(float).tiny)
    print("max relative difference per band:", dict(zip(BANDS, per_band, strict=True)))
    # Measured bound is recorded after evaluating both this and baseline trees.
    assert np.max(per_band) < 1e-2
