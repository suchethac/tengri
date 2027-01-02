# SPDX-License-Identifier: BSD-3-Clause
r"""Rendered lines follow the flux unit of a float32 fit (#4255, #1388).

The band flux of a model with nebular lines is the continuum integral plus the line term
:math:`F_\nu = \sum_i L_i\,T(\lambda_i) (1+z) / (4\pi d_L^2 \int T\,d\nu/\nu)`. A float32 fit
scores fluxes multiplied by ``2**100``, so both terms must carry the factor. A line term
without it drops out of the fitted flux while ``predict_photometry`` still includes it.
"""

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    Fitter,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri._data_setup import find_data_str
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
from tengri.inference.context import InferenceContext
from tengri.utils.scale import FLUX_UNIT_LOG2_F32

pytestmark = pytest.mark.regression_bug

#: H-beta and [OIII] in des_g and des_r, H-alpha in des_i at z = 0.1.
BANDS = ("des_g", "des_r", "des_i", "wise_w1")


def _fit(approx, data=None, noise=None):
    model = SEDModel.build(
        ssp_data=load_ssp_data(find_data_str("fsps_prsc_miles_chabrier.h5")),
        observation=Observation(photometry=Photometry.from_names(list(BANDS))),
        approx=approx,
        redshift=Fixed(0.1),
        sfh={
            "type": "delayed",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(8.0, 12.0),
        },
        neb={
            "type": "cue",
            "ionizing_combine": "per_age",
            "all_params": Fixed(DEFAULT),
            "logU": Uniform(-3.5, -1.5),
        },
    )
    if data is None:
        sample = model.spec.sample(jax.random.PRNGKey(3))
        truth = {n: jnp.asarray(float(v)) for n, v in sample.items()}
        data = np.asarray(model.predict_photometry(truth), dtype=float)
        noise = 0.05 * data
    fitter = Fitter(model, data, noise, data_type="photometry", approx=approx, profile_mass=False)
    return fitter, data, noise


def _value_and_grad(fitter):
    context = InferenceContext.from_target(fitter)
    start, unravel = jax.flatten_util.ravel_pytree(context.initial_params(jax.random.PRNGKey(0)))
    # A stated point: the random start differs between the two precisions.
    point = jnp.asarray(np.linspace(-0.3, 0.4, start.size), start.dtype)
    objective, data_args = context.neg_log_posterior_fn, context.data_args
    value, grad = jax.value_and_grad(lambda v: objective(unravel(v), data_args))(point)
    return np.asarray([float(value), *np.asarray(grad, dtype=float)])


@pytest.mark.parametrize("approx", [None, WavePrecomp()], ids=["exact", "wave_precomp"])
def test_a_float32_fit_scores_the_lines_in_its_flux_unit(approx):
    reference_fit, data, noise = _fit(approx)
    reference = _value_and_grad(reference_fit)
    with jax.enable_x64(False):
        fitter, _, _ = _fit(approx, data, noise)
        single = _value_and_grad(fitter)

        model = fitter.model
        inputs = InferenceContext.from_target(fitter).data_args["_jit_inputs"]
        kernel = model._get_or_build_predict_observables_jit()
        params = model.spec.sample(jax.random.PRNGKey(1))
        args = (
            {n: jnp.asarray(v, jnp.float32) for n, v in params.items()},
            inputs["fixed_values"],
            inputs["ssp_data"],
            inputs["template_data"],
            inputs.get("ztable_data"),
        )
        public = np.asarray(kernel(*args).phot_fnu, dtype=np.float64)
        scored = np.asarray(
            kernel(*args, flux_unit_log2=FLUX_UNIT_LOG2_F32).phot_fnu, dtype=np.float64
        )
    assert np.all(public > 0.0)
    np.testing.assert_array_equal(scored, public * 2.0**FLUX_UNIT_LOG2_F32)
    np.testing.assert_allclose(single, reference, rtol=5e-4)
