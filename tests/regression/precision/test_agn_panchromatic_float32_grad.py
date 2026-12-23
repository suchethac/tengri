# SPDX-License-Identifier: BSD-3-Clause
"""Float32 gradients through the dust-absorbed luminosity, seen by ``agn_panchromatic`` (#3432).

``log_L_absorbed`` is linear in the stellar mass, so ``d log_L_absorbed / d log10 M`` is exactly 1.
In float32 it is 0.896 on the plain star-forming recipe too (no AGN), and the ``agn_ir_frac``
coupling ties the torus amplitude to it, so the ``agn_panchromatic`` gradients are wrong
(``d/d agn_ir_frac`` of ``log sum F`` is 3.02 against 9.28 in float64). The SKIRTOR block alone
agrees with float64 to 1e-5 in value. The cause is the unrepresentable Jacobian of the absorbed
luminosity (~49 dex erg/s) of #1388, so both cases are strict xfails that go red when it is fixed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes

pytestmark = pytest.mark.regression_bug

BANDS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "wise_w1", "wise_w2"]
_REASON = "#1388, #3432: the absorbed-luminosity Jacobian is unrepresentable in float32"


def _model(recipe):
    ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    obs = Observation(photometry=Photometry.from_names(BANDS))
    return SEDModel.build(ssp_data=ssp, observation=obs, **recipe())


def _free_params(model):
    sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
    return {k: float(v) for k, v in sample.items() if k in model.spec.free_params}


def _grad_in(model, params, x64, objective, name):
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        p = {k: jnp.asarray(v, dtype) for k, v in params.items()}
        return float(jax.grad(lambda q: objective(model, q))(p)[name])


def _log_l_absorbed(model, q):
    return jnp.asarray(model.predict_state(q).derived["log_L_absorbed"])


def _log_total_flux(model, q):
    return jnp.log(jnp.sum(jnp.asarray(model.predict_photometry(q))))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=_REASON + ": 0.8956 vs 1.0000 on star_forming_photometry",
)
def test_log_l_absorbed_mass_gradient_is_one_in_float32():
    model = _model(recipes.star_forming_photometry)
    params = _free_params(model)
    g32 = _grad_in(model, params, False, _log_l_absorbed, "sfh_dpl_log_total_mass")
    g64 = _grad_in(model, params, True, _log_l_absorbed, "sfh_dpl_log_total_mass")
    np.testing.assert_allclose(g64, 1.0, rtol=1e-6)
    np.testing.assert_allclose(g32, g64, rtol=1e-3)


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason=_REASON + ": agn_ir_frac gradient 3.02 vs 9.28"
)
def test_agn_panchromatic_ir_frac_gradient_matches_float64():
    model = _model(recipes.agn_panchromatic)
    params = _free_params(model)
    g32 = _grad_in(model, params, False, _log_total_flux, "agn_ir_frac")
    g64 = _grad_in(model, params, True, _log_total_flux, "agn_ir_frac")
    assert np.isfinite(g32)
    assert g32 != 0
    np.testing.assert_allclose(g32, g64, rtol=1e-3)
