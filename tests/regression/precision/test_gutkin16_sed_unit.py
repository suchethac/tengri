# SPDX-License-Identifier: BSD-3-Clause
"""Gutkin16 builds its nebular SED directly in the requested unit (#1388)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.components.nebular.gutkin16 import Gutkin16Backend
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
BARE_SSP = "fsps_prsc_miles_chabrier"
RTOL = 1e-9


def _evaluate():
    model = SEDModel.build(
        ssp_data=tengri.load_ssp(BARE_SSP),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **{**recipes.star_forming_photometry(), "neb": {"type": "gutkin16"}},
    )
    params = {
        k: jnp.asarray(float(v))
        for k, v in dict(model.spec.sample(jax.random.PRNGKey(0))).items()
        if k in model.spec.free_params
    }
    state = model._predict_state_scaled(params)
    output = {
        "photometry": np.asarray(model.predict_photometry(params), dtype=float),
        "rest_sed": np.asarray(state.sed_intrinsic, dtype=float) * 10.0**state.sed_unit_log10,
    }
    return state.sed_unit_log10, output


def _check_forced_matches_plain():
    jax.clear_caches()
    unit0, plain = _evaluate()
    assert unit0 == 0.0
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, forced = _evaluate()
    assert unit == SED_UNIT_LOG10_F32
    for key in plain:
        scale = np.max(np.abs(plain[key])) or 1.0
        np.testing.assert_allclose(forced[key], plain[key], rtol=0, atol=RTOL * scale)


def test_forced_unit_matches_plain():
    _check_forced_matches_plain()


def test_forced_unit_is_forwarded_to_gutkin(monkeypatch):
    seen = []
    original = Gutkin16Backend.predict_nebular_sed

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("sed_unit_log10"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Gutkin16Backend, "predict_nebular_sed", spy)
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        unit, _ = _evaluate()
    assert unit == SED_UNIT_LOG10_F32
    assert seen and all(value == SED_UNIT_LOG10_F32 for value in seen)
