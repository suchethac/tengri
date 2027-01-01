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
spectroscopy (120 px)   2.1e-6       1.6e-5 (f64      3.7e-7 (f64      2.8e-3
                                     curvature)       curvature)
======================  ===========  ===============  ===============  ===============

The spectroscopic posterior has condition number 1.9e6 at its MAP, so epsilon times the
condition number is 0.22, above the 5 % covariance bar (``FLOAT32_COVARIANCE_BAR``). The
float32 curvature there gives a Laplace mean 0.015 sigma and a covariance 3.1 % to
9.5 % off, depending on where the polish stops (the float32 Hessian error times the
condition number is 2.1e-6 * 1.9e6 = 4 against an eigenvalue of 0.94), so the
backend takes the curvature in float64, records the
decline and serves the result; the row above is that path. The photometric fixtures stay in
float32. The Newton polish (up to 20 steps, relative damping, stopping when a step gains
less than epsilon times the loss) takes float32 L-BFGS from 0.4 sigma to 1e-3 sigma.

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
from tengri.inference.backends.laplace import FLOAT32_COVARIANCE_BAR
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug

_SSP = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["sdss_g", "sdss_r", "sdss_i", "sdss_z", "wise_w1"]
N_SAMPLES = 20000

#: fixture -> (max mean difference [sigma], max relative covariance difference)
# "spec" measured 1.29e-5 to 1.35e-5 on GitHub runners (#3632), 2e-5 by owner ruling 2026-12-18.
HESSIAN_BAR = {"narrow": 1e-5, "bound": 2e-5, "spec": 2e-5}
# "spec" measured 1.49e-2 to 1.58e-2 on GitHub runners, 7.1e-3 on fractal (#3632); 2e-2 by owner
# ruling 2026-12-19.
COV_AT_MAP_BAR = {"narrow": 1e-5, "bound": 5e-5, "spec": 2e-2}
LAPLACE_BAR = {
    "narrow": (0.05, 0.02),
    "bound": (0.05, 0.02),
    "spec": (0.05, FLOAT32_COVARIANCE_BAR),
}
#: Which curvature each fixture takes: epsilon x condition number against the bar.
CURVATURE_DTYPE = {"narrow": "float32", "bound": "float32", "spec": "float64"}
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
    return draws.mean(axis=0), np.cov(draws.T), post.diagnostics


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


@pytest.mark.parametrize("fixture", FIXTURES)
def test_float32_laplace_is_served_and_matches_float64(fixture):
    (mean64, cov64, _), (mean32, cov32, diagnostics32) = _runs(fixture)
    assert np.all(np.isfinite(mean32)) and np.all(np.isfinite(cov32))
    assert np.any(mean32 != 0.0) and np.any(cov32 != 0.0)
    assert diagnostics32["curvature_dtype"] == CURVATURE_DTYPE[fixture]
    assert ("float32_curvature_decline" in diagnostics32) == (
        CURVATURE_DTYPE[fixture] == "float64"
    )
    mean_bar, cov_bar = LAPLACE_BAR[fixture]
    assert np.max(np.abs(mean32 - mean64) / np.sqrt(np.diag(cov64))) < mean_bar
    assert np.max(np.abs(cov32 - cov64)) / np.max(np.abs(cov64)) < cov_bar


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


class _RecordingModel:
    """The slice of a model the Laplace backend touches: the decline record."""

    def __init__(self):
        self.declines = []

    def record_decline(self, name, slot, reason):
        self.declines.append((name, slot, reason))


def _rotated_posterior(condition: float):
    """A zero-mean Gaussian whose precision ``Q^T diag(w) Q`` has the given condition number.

    ``Q`` and ``w`` are float64 numpy constants, so float32 mode rounds ``Q`` to 6e-8 and
    that rounding alone moves the weakest eigenvalue by ``1e-7 * condition``.
    """
    rng = np.random.RandomState(3)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    w = np.logspace(0.0, np.log10(condition), 4)

    def logdensity(x, _data_args):
        z = jnp.asarray(q) @ x
        return -0.5 * jnp.sum(jnp.asarray(w) * z * z)

    return logdensity


def _run_rotated(condition: float, x64: bool, model):
    from tengri.inference.backends.laplace import run_laplace

    with jax.enable_x64(x64):
        post = run_laplace(
            key=jax.random.PRNGKey(5),
            logdensity_fn=_rotated_posterior(condition),
            data_args=None,
            position=jnp.zeros(4),
            unravel_fn=lambda v: {"x": v},
            to_physical_fn=lambda p: p,
            model=model,
            n_samples=N_SAMPLES,
            verbose=False,
        )
        return np.cov(np.asarray(post.samples["x"], dtype=np.float64).T), post


def test_float32_laplace_past_the_curvature_limit_is_redone_in_float64_and_recorded():
    """Condition number 1e8: float32 cannot hold the covariance, so float64 serves it.

    Measured: epsilon * condition = 12 against the 0.05 bar. The 1.9e6 fixture above
    (0.22) also takes the float64 curvature; the photometric fixtures stay in float32.
    The float32 Hessian of this posterior is wrong by more than its weakest eigenvalue.
    """
    model = _RecordingModel()
    cov32, post32 = _run_rotated(1e8, False, model)
    cov64, post64 = _run_rotated(1e8, True, _RecordingModel())
    assert post64.diagnostics["curvature_dtype"] == "float64"
    assert post32.diagnostics["curvature_dtype"] == "float64"
    assert [(n, s) for n, s, _ in model.declines] == [("laplace", "float32_curvature")]
    assert "float32 cannot resolve" in model.declines[0][2]
    assert post32.samples["x"].dtype == jnp.float32
    assert np.max(np.abs(cov32 - cov64)) / np.max(np.abs(cov64)) < 0.05


def _line_model(dtype: str):
    """Photometry, spectroscopy and Cue lines on the bare-stellar grid, under x64."""
    from tengri import DEFAULT, Fixed

    obs = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r"]),
        spectroscopy=Spectroscopy(wave_obs=jnp.logspace(3.5, 3.9, 40), calibration_order=0),
    )
    recipe = recipes.mock_recovery_minimal()
    recipe["neb"] = {"type": "cue", "all_params": Fixed(DEFAULT)}
    model = SEDModel.build(
        ssp_data=load_ssp_data(_SSP), observation=obs, forward_dtype=dtype, **recipe
    )
    return model, model.spec.sample(jax.random.PRNGKey(0))


@functools.cache
def _line_outputs(dtype: str):
    with jax.enable_x64(True):
        model, params = _line_model(dtype)
        halpha = jnp.asarray([6564.61])
        return {
            "predict_spectrum": model.predict_spectrum(params).dtype,
            "predict_photometry": model.predict_photometry(params).dtype,
            # Not cast: the accessor keeps the dtype the chain computes in.
            "prediction_magnitudes": model.predict(params).magnitudes().dtype,
            "predict_line_fluxes": model.predict_line_fluxes(
                params, target_wavelengths=halpha
            ).dtype,
            # The kernel the Fitter evaluates.
            "fitter_observables": {
                str(leaf.dtype) for leaf in jax.tree.leaves(model.predict_observables_jit(params))
            },
            # The forward state: not cast, so it shows the dtype the chain computes in.
            "state_sed": model.predict_state(params).sed_observed.dtype,
        }


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_forward_dtype_sets_every_output_path(dtype):
    out = _line_outputs(dtype)
    for name in ("predict_spectrum", "predict_photometry", "predict_line_fluxes"):
        assert out[name] == jnp.dtype(dtype), name
    assert out["fitter_observables"] == {dtype}
    assert out["prediction_magnitudes"] == jnp.float64


def test_forward_dtype_float32_is_tables_and_outputs_not_arithmetic():
    """With float64 parameters under x64 the chain promotes back to float64.

    The forward state is the intermediate the chain returns: it is float64 although
    ``forward_dtype="float32"``, which is why the knob is documented as float32 tables
    plus a float32 output cast and not as float32 arithmetic end to end.
    """
    assert _line_outputs("float32")["state_sed"] == jnp.float64
