# SPDX-License-Identifier: BSD-3-Clause
r"""``Fitter.run("laplace")`` serves float32, and ``forward_dtype`` casts what it says.

Float32 Laplace was refused on the claim that the photometry Hessian is all-NaN in
float32. It is finite, and it agrees with float64. Every bar below is the measured
difference with headroom, and the measured value is written beside it. The Laplace rows
draw ``n_samples=20000`` from one key in both dtypes, so the sampling noise cancels
between them; the Hessian rows evaluate both dtypes at the same float64 MAP.

======================  ===========  ===============  ===============  ===============
fixture                 eps_H        Laplace mean     Laplace cov      cov at the MAP
                        (max|dH|/    [sigma]          (max|dC|/max|C|) (same point)
                        max|H|)
======================  ===========  ===============  ===============  ===============
narrow (1 band)         1.5e-6       0.026            0.0097           1.5e-6
bound (5 bands, truth   3.9e-6       0.026            0.0100           8.7e-6
tau_bc = 0.99 of U(0,1))
spectroscopy (120 px)   2.1e-6       0.99 (see below) 0.22 (see below) 2.8e-3
======================  ===========  ===============  ===============  ===============

The spectroscopic posterior has a condition number of 1.9e6 at its MAP. The float32
gradient there is 0.31 where float64 gives 2.8e-6, so float32 cannot locate the mode
along the weak direction: the Hessian is accurate, the optimizer's endpoint is not. The
float32 Laplace run says so through ``LaplaceNotAtModeWarning`` (Newton decrement above
its tolerance) instead of refusing; the test pins that warning.

Float32 is selected with ``jax.enable_x64(False)``; the module never sets
``JAX_ENABLE_X64``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    generate_mock,
    recipes,
)
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug

_SSP = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["sdss_g", "sdss_r", "sdss_i", "sdss_z", "wise_w1"]
N_SAMPLES = 20000

#: fixture -> (max mean difference [sigma], max relative covariance difference)
HESSIAN_BAR = {"narrow": 1e-5, "bound": 2e-5, "spec": 1e-5}
COV_AT_MAP_BAR = {"narrow": 1e-5, "bound": 5e-5, "spec": 1e-2}
LAPLACE_BAR = {"narrow": (0.05, 0.02), "bound": (0.05, 0.02)}
FIXTURES = tuple(HESSIAN_BAR)


def _build(fixture: str):
    recipe = recipes.mock_recovery_minimal()
    if fixture == "spec":
        obs = Observation(
            spectroscopy=Spectroscopy(wave_obs=jnp.logspace(3.3, 4.0, 120), calibration_order=0)
        )
    else:
        bands = ["sdss_r"] if fixture == "narrow" else _BANDS
        obs = Observation(photometry=Photometry.from_names(bands))
    return SEDModel.build(ssp_data=load_ssp_data(_SSP), observation=obs, **recipe), obs


@functools.cache
def _mock(fixture: str):
    """Float64 data shared by both dtypes."""
    with jax.enable_x64(True):
        model, _ = _build(fixture)
        key_truth, key_mock = jax.random.split(jax.random.PRNGKey(0))
        truth = dict(model.spec.sample(key_truth))
        if fixture == "bound":
            truth["dust_tau_bc"] = jnp.asarray(0.99)
        if fixture == "spec":
            flux_true = model.predict_spectrum(truth)
            noise = jnp.maximum(jnp.abs(flux_true) / 30.0, 1e-3 * jnp.max(jnp.abs(flux_true)))
            flux = flux_true + noise * jax.random.normal(key_mock, flux_true.shape)
        else:
            mock = generate_mock(model, truth, key=key_mock, snr=30.0)
            flux, noise = mock["flux_obs"], mock["noise"]
        return np.asarray(flux, dtype=np.float64), np.asarray(noise, dtype=np.float64)


def _fitter(fixture: str) -> Fitter:
    model, obs = _build(fixture)
    flux, noise = _mock(fixture)
    spectro = fixture == "spec"
    forward = (
        ForwardModel.build(sed=model, observation=obs)
        if spectro
        else ForwardModel.build(sed=model)
    )
    return Fitter(
        forward,
        jnp.asarray(flux),
        jnp.asarray(noise),
        profile_mass=False if spectro else "auto",
        **({"data_type": "spectroscopy"} if spectro else {}),
    )


def _laplace_moments(fixture: str, x64: bool):
    with jax.enable_x64(x64):
        assert jnp.result_type(float) == (jnp.float64 if x64 else jnp.float32)
        post = _fitter(fixture).run("laplace", key=jax.random.PRNGKey(2), n_samples=N_SAMPLES)
        names = sorted(post.samples)
        draws = np.stack([np.asarray(post.samples[n], dtype=np.float64) for n in names], axis=1)
    return draws.mean(axis=0), np.cov(draws.T)


@functools.cache
def _runs(fixture: str):
    return _laplace_moments(fixture, True), _laplace_moments(fixture, False)


def _curvature(fixture: str, x64: bool, map_point):
    """``(MAP, gradient, Hessian)`` of the flat log posterior; the MAP is computed in float64."""
    from tengri.inference.backends.map_dispatch import run_map
    from tengri.inference.backends.mcmc._shared import _get_flat_logdensity
    from tengri.inference.context import InferenceContext
    from tengri.inference.curvature import derivatives

    with jax.enable_x64(x64):
        fitter = _fitter(fixture)
        if map_point is None:
            ctx = InferenceContext.from_target(fitter)
            res = run_map(ctx, key=jax.random.PRNGKey(1), n_steps=1000, verbose=False)
            map_point = ctx.unbounded_from_posterior(res)
        point = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.result_type(float)), map_point)
        logd, _, x, data_args = _get_flat_logdensity(fitter, point)
        _, grad, hess = derivatives(logd, x, data_args)
        assert hess.dtype == jnp.result_type(float)
        return map_point, np.asarray(grad, dtype=np.float64), np.asarray(hess, dtype=np.float64)


@functools.cache
def _curvature_pair(fixture: str):
    map_point, grad64, hess64 = _curvature(fixture, True, None)
    _, grad32, hess32 = _curvature(fixture, False, map_point)
    return grad64, hess64, grad32, hess32


@pytest.mark.parametrize("fixture", FIXTURES)
def test_float32_hessian_is_finite_and_matches_float64(fixture):
    _, hess64, _, hess32 = _curvature_pair(fixture)
    assert np.all(np.isfinite(hess32))
    assert np.any(hess32 != 0.0)
    assert np.max(np.abs(hess32 - hess64)) / np.max(np.abs(hess64)) < HESSIAN_BAR[fixture]
    cov64, cov32 = np.linalg.inv(-hess64), np.linalg.inv(-hess32)
    assert np.max(np.abs(cov32 - cov64)) / np.max(np.abs(cov64)) < COV_AT_MAP_BAR[fixture]


@pytest.mark.parametrize("fixture", FIXTURES)
def test_float32_gradient_is_finite_and_nonzero(fixture):
    _, _, grad32, _ = _curvature_pair(fixture)
    assert np.all(np.isfinite(grad32)) and np.any(grad32 != 0.0)


@pytest.mark.parametrize("fixture", ["narrow", "bound"])
def test_float32_laplace_is_served_and_matches_float64(fixture):
    (mean64, cov64), (mean32, cov32) = _runs(fixture)
    assert np.all(np.isfinite(mean32)) and np.all(np.isfinite(cov32))
    assert np.any(mean32 != 0.0) and np.any(cov32 != 0.0)
    mean_bar, cov_bar = LAPLACE_BAR[fixture]
    assert np.max(np.abs(mean32 - mean64) / np.sqrt(np.diag(cov64))) < mean_bar
    assert np.max(np.abs(cov32 - cov64)) / np.max(np.abs(cov64)) < cov_bar


def test_float32_laplace_on_an_ill_conditioned_posterior_runs_and_says_it_is_off_mode():
    from tengri.config.exceptions import LaplaceNotAtModeWarning

    with pytest.warns(LaplaceNotAtModeWarning):
        mean32, cov32 = _laplace_moments("spec", False)
    assert np.all(np.isfinite(mean32)) and np.all(np.isfinite(cov32))
    assert np.any(mean32 != 0.0) and np.any(cov32 != 0.0)


def _forward_outputs(dtype: str, x64: bool):
    with jax.enable_x64(x64):
        obs = Observation(photometry=Photometry.from_names(_BANDS))
        model = SEDModel.build(
            ssp_data=load_ssp_data(_SSP),
            observation=obs,
            forward_dtype=dtype,
            **recipes.mock_recovery_minimal(),
        )
        params = model.spec.sample(jax.random.PRNGKey(0))
        grad = jax.grad(lambda p: jnp.sum(jnp.log10(model.predict_photometry(p))))(params)
        return model, model.predict_photometry(params), grad


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_forward_dtype_sets_the_forward_output_dtype(dtype):
    model, phot, grad = _forward_outputs(dtype, True)
    assert phot.dtype == jnp.dtype(dtype)
    assert model.ssp_data.ssp_flux.dtype == jnp.dtype(dtype)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in grad.values())
    assert any(np.any(np.asarray(g) != 0.0) for g in grad.values())


def test_forward_dtype_separates_compile_signatures_and_is_quiet():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        m32 = _forward_outputs("float32", True)[0]
    m64 = _forward_outputs("float64", True)[0]
    assert m32.compile_signature() != m64.compile_signature()


def test_forward_dtype_rejects_other_dtypes():
    with pytest.raises(ValueError, match="forward_dtype"):
        obs = Observation(photometry=Photometry.from_names(_BANDS))
        SEDModel.build(
            ssp_data=load_ssp_data(_SSP),
            observation=obs,
            forward_dtype="float16",
            **recipes.mock_recovery_minimal(),
        )
