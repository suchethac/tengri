# SPDX-License-Identifier: BSD-3-Clause
"""D8: a per-band calibration-floor array is wired into the scorer; ``scale`` picks the flux.

The expected values below are written from the closed-form density, not from the code
under test: ``sigma_eff^2 = sigma^2 + (f S)^2`` with ``S`` the model or the observed flux.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Parameters, Uniform
from tengri.config.exceptions import ParameterError
from tengri.inference import channels
from tengri.inference.likelihood import FloorQuery, _floor_kwargs
from tengri.inference.likelihoods.protocol import CensoredLikelihood, StudentTLikelihood
from tengri.observation.noise_model import NoiseModel

pytestmark = pytest.mark.contract

# Tiny fixture: two photometric bands, data d, uncertainty s, model m, per-band floor f.
D = np.array([1.0, 2.0])
S_OBS = np.array([0.1, 0.2])
M = np.array([0.9, 2.5])
F = np.array([0.02, 0.10])


def _student_t_energy(data, sigma_obs, model, floor, flux):
    """Closed-form Gaussian log-density of the floored data, from the formula alone."""
    sigma = np.sqrt(sigma_obs**2 + (floor * flux) ** 2)
    return -(0.5 * np.sum(((data - model) / sigma) ** 2) + np.sum(np.log(sigma)))


def test_per_band_array_matches_hand_formula():
    """(a) The array floor enters sigma_eff band by band, with the model flux."""
    value = StudentTLikelihood(
        jnp.asarray(D), jnp.asarray(S_OBS), f_cal_array=jnp.asarray(F)
    ).log_prob({"phot_fnu": jnp.asarray(M)}, {}, None)
    expected = _student_t_energy(D, S_OBS, M, F, M)
    np.testing.assert_allclose(float(value), expected, rtol=1e-12)


def test_per_band_array_through_scorer_matches_adapter():
    """(a) The scorer's photometry channel reads the same per-band array."""
    preds = SimpleNamespace(params={}, phot_fnu=jnp.asarray(M), spec_fnu=None)
    data = {"data": jnp.asarray(D), "noise": jnp.asarray(S_OBS)}
    noise = channels.NoiseSpec(data_type="photometry", student_t=True, f_cal_array=jnp.asarray(F))
    value = channels._photometry_loglik(preds, data, noise)
    np.testing.assert_allclose(float(value), _student_t_energy(D, S_OBS, M, F, M), rtol=1e-12)


def test_scalar_floor_equals_identical_array_bit_for_bit():
    """(b) A scalar floor and an array of the same value give the same bits."""
    model = jnp.asarray(M)
    scalar = StudentTLikelihood(jnp.asarray(D), jnp.asarray(S_OBS), f_cal=0.05).log_prob(
        {"phot_fnu": model}, {}, None
    )
    array = StudentTLikelihood(
        jnp.asarray(D), jnp.asarray(S_OBS), f_cal_array=jnp.full((2,), 0.05)
    ).log_prob({"phot_fnu": model}, {}, None)
    assert np.asarray(scalar).tobytes() == np.asarray(array).tobytes()


def test_default_scale_is_model_and_unchanged():
    """(d) scale defaults to 'model': the scalar path floors by the model, as before."""
    assert NoiseModel().scale == "model"
    assert StudentTLikelihood(jnp.asarray(D), jnp.asarray(S_OBS)).floor_scale == "model"
    value = StudentTLikelihood(jnp.asarray(D), jnp.asarray(S_OBS), f_cal=0.05).log_prob(
        {"phot_fnu": jnp.asarray(M)}, {}, None
    )
    expected = _student_t_energy(D, S_OBS, M, np.full(2, 0.05), M)
    np.testing.assert_allclose(float(value), expected, rtol=1e-12)


def test_observed_scale_uses_observed_flux():
    """(c) scale='observed' floors by the observed flux d, not the model m."""
    value = StudentTLikelihood(
        jnp.asarray(D), jnp.asarray(S_OBS), f_cal_array=jnp.asarray(F), floor_scale="observed"
    ).log_prob({"phot_fnu": jnp.asarray(M)}, {}, None)
    expected = _student_t_energy(D, S_OBS, M, F, D)
    np.testing.assert_allclose(float(value), expected, rtol=1e-12)
    model_scaled = _student_t_energy(D, S_OBS, M, F, M)
    assert abs(float(value) - model_scaled) > 1e-3


def test_observed_scale_skips_censored_bands():
    """(c) Under scale='observed' an upper limit keeps its measurement uncertainty."""
    mask = jnp.asarray([0, 1])
    value = CensoredLikelihood(
        jnp.asarray(D),
        jnp.asarray(S_OBS),
        mask,
        f_cal_array=jnp.asarray(F),
        floor_scale="observed",
    ).log_prob({"phot_fnu": jnp.asarray(M)}, {}, None)
    # Manual reference: floor band 0 by its observed flux, band 1 left as measured.
    err_manual = jnp.asarray([np.hypot(S_OBS[0], F[0] * D[0]), S_OBS[1]])
    reference = CensoredLikelihood(
        jnp.asarray(D), err_manual, mask, f_cal=0.0, floor_scale="model"
    ).log_prob({"phot_fnu": jnp.asarray(M)}, {}, None)
    np.testing.assert_allclose(float(value), float(reference), rtol=1e-12)
    floored_all = CensoredLikelihood(
        jnp.asarray(D), jnp.asarray(np.hypot(S_OBS, F * D)), mask, f_cal=0.0
    ).log_prob({"phot_fnu": jnp.asarray(M)}, {}, None)
    assert abs(float(value) - float(floored_all)) > 1e-6


def test_wrong_length_array_raises_naming_n_bands():
    """(e) An array whose length is not n_bands is refused and names n_bands."""
    noise = NoiseModel(noise_frac_cal=jnp.asarray([0.02, 0.10]))
    with pytest.raises(ParameterError, match="n_bands=3"):
        noise.validate_array_length(3)
    ctx = FloorQuery(
        model=SimpleNamespace(observation=SimpleNamespace(noise=noise)),
        spec=Parameters(mean_sfh_type=["dpl", "field"]),
        has_spectroscopy=False,
        data_args={},
        eline_marginalize=False,
        eline_fitted=False,
        calibration_marginalize=False,
        data_mask=None,
        data_type="photometry",
        data=jnp.zeros(3),
    )
    with pytest.raises(ParameterError, match="n_bands=3"):
        _floor_kwargs(ctx)


def test_array_refused_with_free_floor_parameter():
    """Q3: a per-band array cannot be combined with a free noise_frac_cal parameter."""
    noise = NoiseModel(noise_frac_cal=jnp.asarray(F))
    ctx = FloorQuery(
        model=SimpleNamespace(observation=SimpleNamespace(noise=noise)),
        spec=Parameters(noise_frac_cal=Uniform(0.01, 0.2), mean_sfh_type=["dpl", "field"]),
        has_spectroscopy=False,
        data_args={},
        eline_marginalize=False,
        eline_fitted=False,
        calibration_marginalize=False,
        data_mask=None,
        data_type="photometry",
        data=jnp.zeros(2),
    )
    with pytest.raises(ParameterError, match="one calibration floor"):
        _floor_kwargs(ctx)


def test_legacy_vi_engine_refuses_array_by_name():
    """(f) The NIFTy VI likelihood refuses a per-band array instead of scoring a Gaussian."""
    from tengri.inference.backends.vi.nifty import _build_nifty_likelihood

    noise = NoiseModel(noise_frac_cal=jnp.asarray(F))
    fitter = SimpleNamespace(model=SimpleNamespace(observation=SimpleNamespace(noise=noise)))
    with pytest.raises(ParameterError, match="legacy VI engine"):
        _build_nifty_likelihood(fitter)


def test_legacy_jit_engine_refuses_array_by_name():
    """(f) The jit (EVI) engine refuses a per-band array by name."""
    from tengri.inference.jit_engine import build_jit_engine

    noise = NoiseModel(noise_frac_cal=jnp.asarray(F))
    fitter = SimpleNamespace(model=SimpleNamespace(observation=SimpleNamespace(noise=noise)))
    with pytest.raises(ParameterError, match="legacy jit engine"):
        build_jit_engine(fitter, {})
