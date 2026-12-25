# SPDX-License-Identifier: BSD-3-Clause
"""Absent spectrum pixels through ``Fitter(presence=...)``.

A fit with data marked absent equals the fit in which those data carry errors so large that
they have no weight, for the data term, the profiled mass and the MAP. (Deleting the pixels
is not the same model: pixel edges lie halfway to the neighbors, so a neighbor of a deleted
pixel covers a wider range.) The numbers stored at an absent
position (garbage, NaN flux, zero error) never matter, for any method, including variational
inference, which whitens with the noise alone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    Data,
    Fitter,
    ForwardModel,
    Observation,
    Parameters,
    Photometry,
    SEDModel,
    Uniform,
)
from tengri.inference.mass_profile import build_profiled_loglikelihood_fn
from tengri.observation.spectroscopy import Spectroscopy
from tests.contract import _channel_fixtures as fixtures
from tests.contract.test_inference_cache_keys import _small_ssp

pytestmark = pytest.mark.contract

BANDS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i"]
WAVE = np.linspace(4000.0, 8000.0, 50)
PIXELS = np.setdiff1d(np.arange(WAVE.size), [7, 8, 23])
BAND = 1
TERM_RTOL = 1e-10
#: Error inflation that leaves a datum a weight of 1e-16.
NO_WEIGHT = 1e8
MAP_RTOL = 1e-6
KINDS = ("spectroscopy", "joint")


def _model(kind):
    joint = {"photometry": Photometry.from_names(BANDS)} if kind != "spectroscopy" else {}
    return SEDModel(
        Parameters(redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0), sfh_dpl_beta=Uniform(0.3, 3.0)),
        _small_ssp(),
        observation=Observation(spectroscopy=Spectroscopy(wave_obs=WAVE), **joint),
    )


@pytest.fixture(scope="module", params=KINDS)
def case(request):
    """The model, its mock, and the presence of every datum."""
    kind = request.param
    full = _model(kind)
    point = dict(full.spec.sample(jax.random.PRNGKey(0)))
    data = np.asarray(full.predict_spectrum(point))
    presence = np.isin(np.arange(WAVE.size), PIXELS).astype(float)
    if kind == "joint":
        data = np.r_[np.asarray(full.predict_photometry(point)), data]
        presence = np.r_[np.arange(len(BANDS)) != BAND, presence].astype(float)
    noise = 0.1 * np.abs(data)
    data = data * (1.0 + 0.05 * np.sin(np.arange(data.size)))
    return kind, full, data, noise, presence


def _absent(case, flux=np.nan, error=0.0, **kw):
    kind, full, data, noise, presence = case
    keep = presence > 0
    return Fitter(
        full,
        jnp.asarray(np.where(keep, data, flux)),
        jnp.asarray(np.where(keep, noise, error)),
        data_type=kind,
        presence=presence,
        **kw,
    )


def _weightless(case, **kw):
    kind, full, data, noise, presence = case
    noise = np.where(presence > 0, noise, NO_WEIGHT * noise)
    return Fitter(full, jnp.asarray(data), jnp.asarray(noise), data_type=kind, **kw)


def _change(log_prob, physical):
    """Difference of a log probability between two points, free of its normalization."""
    moved = {k: v * 1.1 for k, v in physical.items()}
    return float(log_prob(moved)) - float(log_prob(physical))


def test_the_data_term_ignores_the_absent_data(case):
    changes = []
    for fitter in (_absent(case), _weightless(case)):
        term, physical = fixtures.build_term(fitter)
        changes.append(_change(lambda p, f=fitter, t=term: t.log_prob(p, f._data_args), physical))
    assert abs(changes[1]) > 1e-3
    np.testing.assert_allclose(changes[0], changes[1], rtol=TERM_RTOL)


def test_the_profiled_mass_likelihood_ignores_the_absent_data(case):
    changes = []
    for fitter in (_absent(case, profile_mass=True), _weightless(case, profile_mass=True)):
        log_prob = build_profiled_loglikelihood_fn(fitter)
        physical = fixtures.physical_params(fitter)
        changes.append(_change(lambda p, f=fitter, g=log_prob: g(p, f._data_args), physical))
    assert abs(changes[1]) > 1e-3
    np.testing.assert_allclose(changes[0], changes[1], rtol=TERM_RTOL)


def test_the_map_fit_ignores_the_absent_data(case):
    absent, weightless = _absent(case).run("map"), _weightless(case).run("map")
    assert set(absent.params) == set(weightless.params)
    for name, value in absent.params.items():
        np.testing.assert_allclose(
            np.asarray(value), np.asarray(weightless.params[name]), rtol=MAP_RTOL, err_msg=name
        )


def test_variational_inference_ignores_the_numbers_at_absent_positions(case):
    """The same fit with other finite numbers at the absent positions gives the same draws."""
    data = case[2]
    scale = float(np.median(np.abs(data)))
    runs = [
        _absent(case, flux=flux * scale, error=0.01 * scale).run(
            "vi", key=jax.random.PRNGKey(1), verbose=False, n_iterations=5
        )
        for flux in (1.0, 30.0)
    ]
    for name, value in runs[0].params.items():
        np.testing.assert_array_equal(
            np.asarray(value), np.asarray(runs[1].params[name]), err_msg=name
        )


def test_no_absent_pixel_leaves_the_data_bundle_unchanged(case):
    kind, full, data, noise, presence = case
    fitter = Fitter(
        full,
        jnp.asarray(data),
        jnp.asarray(noise),
        data_type=kind,
        presence=np.ones_like(presence),
    )
    assert not {"presence", "spec_presence"} & set(fitter._data_args)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p[:-1], "expected"),
        (lambda p: np.where(p > 0, 0.5, 0.0), "0 \\(absent\\) and 1 \\(present\\)"),
        (np.zeros_like, "every datum absent"),
    ],
)
def test_an_unusable_presence_is_refused(case, change, message):
    kind, full, data, noise, presence = case
    with pytest.raises(ValueError, match=message):
        Fitter(full, data, noise, data_type=kind, presence=change(presence))


def test_absent_pixels_are_refused_with_a_pixel_covariance():
    n = WAVE.size
    model = SEDModel(
        Parameters(redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0)),
        _small_ssp(),
        observation=Observation(
            spectroscopy=Spectroscopy(wave_obs=WAVE, covariance=jnp.eye(n) * 1e-60)
        ),
    )
    presence = np.ones(n)
    presence[5] = 0.0
    with pytest.raises(ValueError, match="pixel covariance"):
        Fitter(
            model,
            np.full(n, 1e-29),
            np.full(n, 1e-30),
            data_type="spectroscopy",
            presence=presence,
        )


def test_absent_pixels_are_refused_with_a_user_likelihood(case):
    from tengri.inference.likelihoods import GaussianLikelihood

    kind, full, data, noise, presence = case
    with pytest.raises(ValueError, match="user-supplied likelihood"):
        Fitter(
            full,
            data,
            noise,
            data_type=kind,
            presence=presence,
            likelihood=GaussianLikelihood(data, noise, channel="spec_fnu"),
        )


def test_a_data_record_marks_the_same_data_absent(case):
    """``fit(Data(..., presence=, spectrum_presence=))`` equals ``fit(presence=)``."""
    kind, full, data, noise, presence = case
    flux, error = np.where(presence > 0, data, np.nan), np.where(presence > 0, noise, 0.0)
    n_bands = data.size - WAVE.size
    record = {
        "spectrum": (flux[n_bands:], error[n_bands:]),
        "spectrum_presence": presence[n_bands:],
    }
    if kind == "joint":
        record |= {
            "photometry": (flux[:n_bands], error[:n_bands]),
            "presence": presence[:n_bands],
        }
    forward = ForwardModel.build(sed=full, observation=full.observation)
    from_record = forward.fit(Data(**record), method="map").params
    from_arrays = forward.fit(flux, error, data_type=kind, presence=presence, method="map").params
    unmasked = forward.fit(
        data * (1.0 + (presence == 0)), noise, data_type=kind, method="map"
    ).params
    for name, value in from_arrays.items():
        np.testing.assert_allclose(from_record[name], value, rtol=MAP_RTOL, err_msg=name)
    assert any(not np.allclose(from_record[k], unmasked[k], rtol=1e-3) for k in from_arrays)


def test_a_mask_beside_a_data_record_is_refused(case):
    _kind, full, data, noise, presence = case
    n_bands = data.size - WAVE.size
    record = Data(spectrum=(data[n_bands:], noise[n_bands:]))
    forward = ForwardModel.build(sed=full, observation=full.observation)
    with pytest.raises(TypeError, match="ambiguous"):
        forward.fit(record, presence=presence, method="map")


def test_the_summary_takes_the_median_snr_of_the_present_data(case):
    kind, full, data, noise, presence = case
    presence = np.where(np.arange(data.size) < data.size - 5, 0.0, 1.0)  # most data absent
    text = Fitter(full, data, noise, data_type=kind, presence=presence, approx=None).summary()
    expected = np.median(np.abs(data / noise)[presence == 1])
    assert f"Median S/N:  {expected:.1f}\n" in text
