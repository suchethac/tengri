# SPDX-License-Identifier: BSD-3-Clause
"""D8: the censored (upper/lower limit) data term honors the model's floor scale and array.

The censored branch of :func:`~tengri.inference.data_term._noise_of` builds its
:class:`~tengri.inference.channels.NoiseSpec` without ``floor_scale`` and
``f_cal_array``, so a model carrying ``NoiseModel(scale='observed')`` or a per-band
``calibration_floor`` array was silently scored with a model-scaled scalar floor.

The expected values are the closed-form density written from the formula alone:
detected bands use ``sigma_eff^2 = sigma^2 + (f S)^2`` (with the log-sigma term kept)
and limits use the normal CDF at the uninflated measurement uncertainty. S is the
observed flux for ``scale='observed'`` and the model flux for ``scale='model'``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import norm

from tengri import Parameters, SEDModel, Uniform
from tengri.inference.data_term import DataTermOptions, build_data_term
from tengri.observation.noise_model import NoiseModel
from tengri.observation.observation import Observation
from tengri.observation.photometry_config import Photometry
from tests.contract.test_inference_cache_keys import _small_ssp

pytestmark = pytest.mark.contract

BANDS = ["sdss_g", "sdss_r", "sdss_i"]


def _model(noise: NoiseModel) -> SEDModel:
    """Smallest photometry model carrying the given noise model."""
    ssp = _small_ssp()
    obs = Observation(photometry=Photometry.from_names(BANDS), noise=noise)
    spec = Parameters(
        redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0), sfh_dpl_beta=Uniform(0.3, 3.0)
    )
    return SEDModel(spec, ssp, observation=obs)


def _free_params(model: SEDModel) -> dict:
    """Free parameters only: safe to pass straight to the forward model."""
    return dict(model.spec.sample(jax.random.PRNGKey(0)))


def _physical_params(model: SEDModel) -> dict:
    """Free parameters plus the Fixed values the term reads ``noise_frac_cal`` from.

    The forward model itself is evaluated with the free subset only (Fixed keys are
    refused at call time), but the likelihood term needs the Fixed values merged in so
    ``resolve_floor`` finds ``noise_frac_cal``.
    """
    params = dict(_free_params(model))
    params.update(model.spec.get_fixed_values())
    return model.spec.resolve_mirrors(params)


def _censored_ref(pred, obs, err, mask, floor, scale):
    """Closed-form censored log-likelihood, independent of the code under test.

    Detected bands: floored Gaussian, ``sigma_eff = hypot(sigma, f S)``, with the
    ``ln sigma_eff`` term kept. Limits: normal CDF at the uninflated uncertainty.
    """
    flux = jnp.abs(jnp.asarray(obs if scale == "observed" else pred))
    sigma = jnp.hypot(jnp.asarray(err), jnp.asarray(floor) * flux)
    e_det = -(0.5 * ((obs - pred) / sigma) ** 2 + jnp.log(sigma))
    z_upper = (obs - pred) / jnp.asarray(err)
    z_lower = (pred - obs) / jnp.asarray(err)
    e_upper = norm.logcdf(z_upper)
    e_lower = norm.logcdf(z_lower)
    e = jnp.where(mask == 1, e_upper, jnp.where(mask == -1, e_lower, e_det))
    return jnp.sum(e)


def _term_value(model, data, err, mask):
    data_args = {
        "data": jnp.asarray(data),
        "noise": jnp.asarray(err),
        "data_mask": jnp.asarray(mask),
    }
    term = build_data_term(
        model,
        spec=model.spec,
        data_args=data_args,
        options=DataTermOptions(data_type="photometry"),
        likelihood=None,
    )
    return float(term.log_prob(_physical_params(model), data_args))


def test_observed_scale_honored_on_detected_bands():
    """scale='observed' floors detected bands by the observed flux, not the model flux."""
    model = _model(NoiseModel(calibration_floor=0.1, scale="observed"))
    free = _free_params(model)
    pred = jnp.asarray(model.predict_photometry(free))
    err = 0.1 * jnp.abs(pred)
    data = jnp.where(jnp.asarray([0, 0, 1]) == 0, pred * 1.5, pred * 0.5)
    mask = jnp.asarray([0, 0, 1])
    value = _term_value(model, data, err, mask)
    observed = _censored_ref(pred, data, err, mask, 0.1, "observed")
    np.testing.assert_allclose(float(value), float(observed), rtol=1e-10)
    model_scaled = _censored_ref(pred, data, err, mask, 0.1, "model")
    assert abs(float(value) - float(model_scaled)) > 1e-3


def test_per_band_array_used_not_the_scalar_parameter():
    """A per-band calibration_floor array is applied band by band in the censored term."""
    floor = jnp.asarray([0.02, 0.05, 0.10])
    model = _model(NoiseModel(calibration_floor=floor, scale="observed"))
    free = _free_params(model)
    pred = jnp.asarray(model.predict_photometry(free))
    err = 0.1 * jnp.abs(pred)
    data = jnp.where(jnp.asarray([0, 0, 1]) == 0, pred * 1.5, pred * 0.5)
    mask = jnp.asarray([0, 0, 1])
    value = _term_value(model, data, err, mask)
    observed = _censored_ref(pred, data, err, mask, floor, "observed")
    np.testing.assert_allclose(float(value), float(observed), rtol=1e-10)
    # The array is used, not a scalar floor equal to its first entry.
    scalar = _censored_ref(pred, data, err, mask, float(floor[0]), "observed")
    assert abs(float(value) - float(scalar)) > 1e-3
