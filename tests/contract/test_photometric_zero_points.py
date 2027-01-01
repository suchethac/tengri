# SPDX-License-Identifier: BSD-3-Clause
r"""Contract: ``Photometry(calibration=ZeroPoints(...))`` scales each band by ``1 + e_b``.

``e_b ~ N(0, s_b^2)`` is either sampled (``phot_zp_offset_<filter>``) or integrated out. The
marginal is checked against numerical integration over the zero points, with every
normalization kept, so an error in the log-determinant term cannot hide.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_ndtr

from tengri import (
    Fixed,
    ForwardModel,
    LineTreatment,
    Parameters,
    PolynomialCalibration,
    SEDModel,
    Spectroscopy,
    Uniform,
    WavePrecomp,
)
from tengri.config.exceptions import ParameterError
from tengri.forward.batched_spectrum import check_template_model
from tengri.inference.fitter import Fitter
from tengri.inference.loss_functions import build_loglikelihood_fn
from tengri.inference.mass_profile import _check_guards
from tengri.observation.noise_model import NoiseModel, has_variable_noise, observation_noise
from tengri.observation.observation import Observation
from tengri.observation.photometry_config import Photometry
from tengri.observation.zero_points import ZeroPoints
from tests.contract.test_inference_cache_keys import _small_ssp

pytestmark = pytest.mark.contract

BANDS = ("sdss_g", "sdss_r", "sdss_i")
OFFSETS = tuple(f"phot_zp_offset_{name}" for name in BANDS)
SIGMAS = (0.03, 0.10, 0.25)
POINT = {"sfh_dpl_alpha": 1.3, "sfh_dpl_beta": 0.9}
PINNED = {
    "sfh_dpl_log_total_mass": 10.0,
    "sfh_dpl_tau_gyr": 2.0,
    "sfh_dpl_age_frac": 0.6,
    "met_logzsol": 0.0,
    "dust_tau_bc": 0.5,
    "dust_tau_diff": 0.3,
}
OTHER = {"sfh_dpl_alpha": 3.1, "sfh_dpl_beta": 2.2}


def _model(
    calibration=None, noise=None, bands=BANDS, spectroscopy=None, free_mass=False
) -> SEDModel:
    observation = Observation(
        photometry=Photometry.from_names(list(bands), calibration=calibration),
        noise=noise,
        spectroscopy=spectroscopy,
    )
    pinned = {name: Fixed(value) for name, value in PINNED.items()}
    if free_mass:
        pinned = {**pinned, "sfh_dpl_log_total_mass": Uniform(8.0, 12.0)}
    spec = Parameters(
        redshift=0.1,
        sfh_dpl_alpha=Uniform(0.5, 4.0),
        sfh_dpl_beta=Uniform(0.3, 3.0),
        **pinned,
    )
    return SEDModel(spec, _small_ssp(), observation=observation)


def _data():
    """Fluxes away from the model by an amount comparable to the zero-point widths."""
    flux = np.asarray(_model().predict_photometry(POINT))
    return flux * np.array([1.05, 0.88, 1.30]), 0.04 * np.abs(flux)


def _log_likelihood(model, params) -> float:
    data, noise = _data()
    fitter = Fitter(
        model, jnp.asarray(data), jnp.asarray(noise), data_type="photometry", approx=None
    )
    return float(build_loglikelihood_fn(fitter)(params, fitter._data_args))


def _log_integral(flux, data, noise, sigmas) -> float:
    r"""``sum_b ln int N(d; m (1 + e), sigma^2) N(e; 0, s^2) de`` by direct summation."""
    total = 0.0
    for m, d, sig, s in zip(flux, data, noise, sigmas, strict=True):
        e = np.linspace(-12.0 * s, 12.0 * s, 200_001)
        integrand = np.exp(-0.5 * ((d - m * (1.0 + e)) / sig) ** 2 - 0.5 * (e / s) ** 2)
        norm = 2.0 * np.pi * s  # the data noise is a constant of the comparison
        total += np.log(np.trapezoid(integrand, e) / norm)
    return total


def _marginal_model(noise=None):
    return _model(ZeroPoints(prior_sigma=SIGMAS, marginalize=True), noise=noise)


@pytest.mark.parametrize("sigmas", [SIGMAS, (0.1, 0.1, 0.1)])
def test_marginal_equals_the_numerical_integral_over_the_zero_points(sigmas):
    """Gaussian errors: closed form equals quadrature at two points, log-determinant included.

    The difference between two parameter points removes only constants of the data, so the
    model-dependent ``ln sigma_eff`` term is part of what is compared.
    """
    data, noise = _data()
    prior = sigmas if len(set(sigmas)) > 1 else sigmas[0]
    model = _model(ZeroPoints(prior_sigma=prior, marginalize=True))
    plain = _model()
    fluxes = [np.asarray(plain.predict_photometry(p)) for p in (POINT, OTHER)]
    exact = [_log_integral(f, data, noise, sigmas) for f in fluxes]
    ours = [_log_likelihood(model, p) for p in (POINT, OTHER)]
    assert ours[0] - ours[1] == pytest.approx(exact[0] - exact[1], rel=1e-8)

    # The comparison can see the log-determinant: without it the difference changes.
    log_det = [np.sum(np.log(np.hypot(noise, np.asarray(sigmas) * f) / noise)) for f in fluxes]
    assert abs(log_det[0] - log_det[1]) > 1e-3


def test_sampled_offsets_scale_each_band():
    """``phot_zp_offset_<filter>`` multiplies its own band by ``1 + e`` and no other."""
    model = _model(ZeroPoints(prior_sigma=SIGMAS))
    assert set(OFFSETS) <= set(model.spec.free_params)
    plain = np.asarray(_model().predict_photometry(POINT))
    offsets = dict(zip(OFFSETS, (0.02, -0.1, 0.3), strict=True))
    scaled = np.asarray(model.predict_photometry({**POINT, **offsets}))
    np.testing.assert_allclose(scaled / plain, [1.02, 0.9, 1.3], rtol=1e-12)
    for name, width in zip(OFFSETS, SIGMAS, strict=True):
        assert float(model.spec.get_distribution(name).sigma) == pytest.approx(width)


def test_sampled_likelihood_is_the_gaussian_of_the_scaled_flux():
    """The sampled form is the integrand of the marginal: chi-square against m (1 + e)."""
    data, noise = _data()
    model = _model(ZeroPoints(prior_sigma=SIGMAS))
    flux = np.asarray(_model().predict_photometry(POINT))
    offsets = (0.05, -0.08, 0.2)
    zeros = dict.fromkeys(OFFSETS, 0.0)
    moved = dict(zip(OFFSETS, offsets, strict=True))
    chi2 = [
        np.sum(((data - flux * (1.0 + np.asarray(e))) / noise) ** 2)
        for e in ((0.0, 0.0, 0.0), offsets)
    ]
    ours = [_log_likelihood(model, {**POINT, **e}) for e in (zeros, moved)]
    assert ours[1] - ours[0] == pytest.approx(-0.5 * (chi2[1] - chi2[0]), rel=1e-10)


def test_marginal_adds_no_free_parameter_and_keeps_the_model_flux():
    """Integrated zero points change the likelihood only."""
    model, plain = _marginal_model(), _model()
    assert set(model.spec.free_params) == set(plain.spec.free_params)
    np.testing.assert_array_equal(
        np.asarray(model.predict_photometry(POINT)), np.asarray(plain.predict_photometry(POINT))
    )


def test_student_t_keeps_its_degrees_of_freedom():
    """The marginal width joins the Student-t scale; the declared dof survives."""
    noise = observation_noise(_marginal_model(noise=NoiseModel(student_t_dof=5.0)))
    assert noise.student_t_dof == 5.0
    np.testing.assert_allclose(np.asarray(noise.per_band_floor), SIGMAS)


def test_gradient_with_respect_to_an_offset_is_finite_and_right():
    model = _model(ZeroPoints(prior_sigma=0.1))
    plain = np.asarray(_model().predict_photometry(POINT))

    def first_band(offset):
        rest = dict.fromkeys(OFFSETS, 0.0)
        return model.predict_photometry({**POINT, **rest, OFFSETS[0]: offset})[0] / plain[0]

    assert float(jax.grad(first_band)(0.07)) == pytest.approx(1.0, rel=1e-10)


def test_uncalibrated_photometry_keeps_its_cache_key():
    """Only a set that carries zero points gets a new key, and each setting its own."""
    photometry = Photometry.from_names(list(BANDS))
    keys = {photometry.cache_key()}
    assert dataclasses.replace(photometry, calibration=None).cache_key() in keys
    for calibration in (
        ZeroPoints(prior_sigma=0.1),
        ZeroPoints(prior_sigma=0.2),
        ZeroPoints(prior_sigma=0.1, marginalize=True),
    ):
        keys.add(dataclasses.replace(photometry, calibration=calibration).cache_key())
    assert len(keys) == 4


def test_missing_width_is_refused():
    with pytest.raises(ValueError, match="prior_sigma"):
        ZeroPoints()


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), (0.1, 0.0, 0.1)])
def test_bad_width_is_refused(bad):
    with pytest.raises(ValueError, match="prior_sigma"):
        ZeroPoints(prior_sigma=bad)


def test_wrong_number_of_widths_is_refused():
    with pytest.raises(ParameterError, match="2"):
        Photometry.from_names(list(BANDS), calibration=ZeroPoints(prior_sigma=(0.1, 0.2)))


def test_marginal_beside_a_noise_frac_cal_is_refused():
    """Both describe a fractional flux error, so together they would count it twice."""
    with pytest.raises(ParameterError, match="noise_frac_cal"):
        _marginal_model(noise=NoiseModel(noise_frac_cal=0.05))


def test_marginal_beside_a_line_treatment_is_refused():
    """Line amplitudes reach the bands without the zero-point factor."""
    with pytest.raises(ParameterError, match="LineTreatment"):
        Observation(
            photometry=Photometry.from_names(list(BANDS), calibration=ZeroPoints(prior_sigma=0.1)),
            line_treatment=LineTreatment(mode="marginalized"),
        )


def test_sampled_offsets_need_distinct_filter_names():
    with pytest.raises(ParameterError, match="repeat"):
        Photometry.from_names(["sdss_g", "sdss_g"], calibration=ZeroPoints(prior_sigma=0.1))


@pytest.mark.parametrize("approx", [None, WavePrecomp()])
def test_every_prediction_surface_applies_the_factor_once(approx):
    """The exact path, the band table and ``predict(...).photometry()`` agree on the factor."""
    model = _model(ZeroPoints(prior_sigma=0.1)).with_approx(approx)
    moved = {**POINT, **dict(zip(OFFSETS, (0.02, -0.1, 0.3), strict=True))}
    zeros = {**POINT, **dict.fromkeys(OFFSETS, 0.0)}
    surfaces = [model.predict_photometry, lambda p: model.predict(p).photometry()]
    if approx is not None:
        surfaces.append(lambda p: model.predict(p).photometry(approx=True))
    for surface in surfaces:
        ratio = np.asarray(surface(moved)) / np.asarray(surface(zeros))
        np.testing.assert_allclose(ratio, [1.02, 0.9, 1.3], rtol=1e-12)


@pytest.mark.parametrize("approx", [None, WavePrecomp()])
def test_joint_forward_applies_the_factor_once_and_leaves_the_spectrum(approx):
    """``predict_observables`` of a joint model scales the bands and not the spectrum."""
    spectroscopy = Spectroscopy(wave_obs=jnp.linspace(4500.0, 6500.0, 40))
    model = _model(ZeroPoints(prior_sigma=0.1), spectroscopy=spectroscopy).with_approx(approx)
    forward = ForwardModel.build(sed=model, observation=model.observation)
    moved = forward.predict_observables(
        {**POINT, **dict(zip(OFFSETS, (0.02, -0.1, 0.3), strict=True))}
    )
    zeros = forward.predict_observables({**POINT, **dict.fromkeys(OFFSETS, 0.0)})
    ratio = np.asarray(moved["phot_fnu"]) / np.asarray(zeros["phot_fnu"])
    np.testing.assert_allclose(ratio, [1.02, 0.9, 1.3], rtol=1e-12)
    np.testing.assert_array_equal(moved["spec_fnu"], zeros["spec_fnu"])


def test_runtime_filters_carry_no_zero_point():
    model = _model(ZeroPoints(prior_sigma=0.1))
    moved = {**POINT, **dict.fromkeys(OFFSETS, 0.2)}
    got = np.asarray(model.predict(moved).photometry(filters=list(BANDS)))
    np.testing.assert_allclose(got, np.asarray(_model().predict_photometry(POINT)), rtol=1e-12)


def test_marginal_zero_points_count_as_variable_noise():
    """Paths that need a fixed band error (mass profiling, limits under VI) must see them."""
    plain = _model()
    assert not has_variable_noise(plain, plain.spec)
    model = _marginal_model()
    assert has_variable_noise(model, model.spec)


@pytest.mark.parametrize("side", [1, -1])
def test_a_marginal_limit_equals_the_numerical_integral(side):
    """An upper (1) or lower (-1) limit is widened by the zero point like a measurement."""
    data, noise = _data()
    mask = np.array([0, 0, side])

    def ours(params):
        fitter = Fitter(
            _marginal_model(),
            jnp.asarray(data),
            jnp.asarray(noise),
            data_type="photometry",
            data_mask=jnp.asarray(mask),
            approx=None,
        )
        return float(build_loglikelihood_fn(fitter)(params, fitter._data_args))

    def exact(params):
        flux = np.asarray(_model().predict_photometry(params))
        s = SIGMAS[2]
        e = np.linspace(-12.0 * s, 12.0 * s, 200_001)
        inside = np.exp(log_ndtr(side * (data[2] - flux[2] * (1.0 + e)) / noise[2]))
        prior = np.exp(-0.5 * (e / s) ** 2) / (np.sqrt(2.0 * np.pi) * s)
        detected = _log_integral(flux[:2], data[:2], noise[:2], SIGMAS[:2])
        return detected + np.log(np.trapezoid(inside * prior, e))

    assert ours(POINT) - ours(OTHER) == pytest.approx(exact(POINT) - exact(OTHER), rel=1e-6)


def test_mass_profiling_refuses_marginal_zero_points():
    """The closed-form mass needs band errors that do not depend on the model flux."""
    data, noise = _data()

    def reason(model):
        fitter = Fitter(
            model,
            jnp.asarray(data),
            jnp.asarray(noise),
            data_type="photometry",
            approx=None,
            profile_mass=False,
        )
        return _check_guards(fitter, None)[0] or ""

    marginal = ZeroPoints(prior_sigma=SIGMAS, marginalize=True)
    assert "variable" in reason(_model(marginal, free_mass=True))
    assert reason(_model(free_mass=True)) == ""


def test_marginal_beside_a_marginal_spectrum_calibration_is_refused():
    """The joint marginal term cannot score the widened band errors, so it says so."""
    wave = jnp.linspace(4500.0, 6500.0, 40)

    def score(zero_points):
        polynomial = PolynomialCalibration(order=2, prior_sigma=0.1, marginalize=True)
        model = _model(
            zero_points, spectroscopy=Spectroscopy(wave_obs=wave, calibration=polynomial)
        )
        flux = jnp.concatenate([model.predict_photometry(POINT), model.predict_spectrum(POINT)])
        fitter = Fitter(model, flux, 0.05 * jnp.abs(flux), data_type="joint", approx=None)
        return float(build_loglikelihood_fn(fitter)(POINT, fitter._data_args))

    assert np.isfinite(score(None))
    with pytest.raises(ParameterError, match="ZeroPoints"):
        score(ZeroPoints(prior_sigma=0.1, marginalize=True))


def test_batched_spectra_refuse_marginal_zero_points():
    spectroscopy = Spectroscopy(wave_obs=jnp.linspace(4500.0, 6500.0, 40))
    check_template_model(_model(ZeroPoints(prior_sigma=0.1), spectroscopy=spectroscopy))
    with pytest.raises(ValueError, match="zero points"):
        check_template_model(
            _model(ZeroPoints(prior_sigma=0.1, marginalize=True), spectroscopy=spectroscopy)
        )
