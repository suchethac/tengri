# SPDX-License-Identifier: BSD-3-Clause
"""``force_sed_unit_log10`` reaches the compiled program whatever ran before it (#1388).

The unit is decided while a program is traced; it is not part of any jit key or compile
signature. Without clearing the compiled programs on entering the block, a forced call after a
plain one reuses the plain program, and every ``forced == plain`` test passes vacuously. These
tests run plain, forced and plain again on ONE model without clearing caches themselves, and
count the traces: the forced call must trace again, with the unit set.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]


def _model_and_params():
    model = SEDModel.build(
        ssp_data=tengri.load_ssp("fsps_prsc_miles_chabrier"),
        observation=Observation(photometry=Photometry.from_names(BANDS)),
        **recipes.star_forming_photometry(),
    )
    sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
    params = {k: jnp.asarray(float(v)) for k, v in sample.items() if k in model.spec.free_params}
    return model, params


def _record_units(model):
    """Wrap the scaled forward pass: every trace of it appends the unit the state carries."""
    seen = []
    original = model._predict_state_scaled

    def recording(*args, **kwargs):
        state = original(*args, **kwargs)
        seen.append(state.sed_unit_log10)
        return state

    model._predict_state_scaled = recording
    return seen


def test_a_forced_call_after_a_plain_call_traces_with_the_unit():
    model, params = _model_and_params()
    seen = _record_units(model)
    plain = np.asarray(model.predict_photometry(params))
    assert seen and set(seen) == {0.0}
    seen.clear()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        forced = np.asarray(model.predict_photometry(params))
        assert seen, "the forced call reused the plain program: the unit never reached a trace"
        assert set(seen) == {SED_UNIT_LOG10_F32}
        assert model._predict_state_scaled(params).sed_unit_log10 == SED_UNIT_LOG10_F32
    np.testing.assert_allclose(forced, plain, rtol=1e-12, atol=0)


def test_a_plain_call_after_a_forced_call_traces_without_the_unit():
    model, params = _model_and_params()
    seen = _record_units(model)
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        forced = np.asarray(model.predict_photometry(params))
        assert set(seen) == {SED_UNIT_LOG10_F32}
    seen.clear()
    plain = np.asarray(model.predict_photometry(params))
    assert seen, "the plain call reused the forced program"
    assert set(seen) == {0.0}
    np.testing.assert_allclose(plain, forced, rtol=1e-12, atol=0)
