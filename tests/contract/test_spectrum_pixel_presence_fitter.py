# SPDX-License-Identifier: BSD-3-Clause
"""Absent spectrum pixels through ``Fitter(presence=...)``.

A fit with pixels marked absent equals the fit on a spectrum from which those pixels were
removed, for the data term, the profiled mass and the MAP. The numbers stored at an absent
position (garbage, NaN flux, zero error) never matter, for any method, including variational
inference, which whitens with the noise alone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fitter, Observation, Parameters, Photometry, SEDModel, Uniform
from tengri.inference.mass_profile import build_profiled_loglikelihood_fn
from tengri.observation.spectroscopy import Spectroscopy
from tests.contract import _channel_fixtures as fixtures
from tests.contract.test_inference_cache_keys import _small_ssp

pytestmark = pytest.mark.contract

BANDS = ["sdss_u", "sdss_g", "sdss_r", "sdss_i"]
WAVE = np.linspace(4000.0, 8000.0, 50)
#: The end pixels stay, so both spectra span the same range.
PIXELS = np.setdiff1d(np.arange(WAVE.size), [7, 8, 23])
BAND = 1
TERM_RTOL = 1e-10
MAP_RTOL = 1e-6
KINDS = ("spectroscopy", "joint")


def _model(kind, wave, bands=BANDS):
    joint = {"photometry": Photometry.from_names(bands)} if kind != "spectroscopy" else {}
    return SEDModel(
        Parameters(redshift=0.1, sfh_dpl_alpha=Uniform(0.5, 4.0), sfh_dpl_beta=Uniform(0.3, 3.0)),
        _small_ssp(),
        observation=Observation(spectroscopy=Spectroscopy(wave_obs=wave), **joint),
    )


@pytest.fixture(scope="module", params=KINDS)
def case(request):
    """Full and reduced models, the full mock, and the presence of every datum."""
    kind = request.param
    full = _model(kind, WAVE)
    point = dict(full.spec.sample(jax.random.PRNGKey(0)))
    data = np.asarray(full.predict_spectrum(point))
    presence = np.isin(np.arange(WAVE.size), PIXELS).astype(float)
    bands = BANDS
    if kind == "joint":
        data = np.r_[np.asarray(full.predict_photometry(point)), data]
        presence = np.r_[np.arange(len(BANDS)) != BAND, presence].astype(float)
        bands = [b for i, b in enumerate(BANDS) if i != BAND]
    noise = 0.1 * np.abs(data)
    data = data * (1.0 + 0.05 * np.sin(np.arange(data.size)))
    return kind, full, _model(kind, WAVE[PIXELS], bands), data, noise, presence


def _absent(case, flux=np.nan, error=0.0, **kw):
    kind, full, _, data, noise, presence = case
    keep = presence > 0
    return Fitter(
        full,
        jnp.asarray(np.where(keep, data, flux)),
        jnp.asarray(np.where(keep, noise, error)),
        data_type=kind,
        presence=presence,
        **kw,
    )


def _removed(case, **kw):
    kind, _, reduced, data, noise, presence = case
    keep = presence > 0
    return Fitter(reduced, jnp.asarray(data[keep]), jnp.asarray(noise[keep]), data_type=kind, **kw)


def test_the_data_term_equals_the_term_of_the_removed_data(case):
    absent, removed = _absent(case), _removed(case)
    term_a, physical = fixtures.build_term(absent)
    term_r, _ = fixtures.build_term(removed)
    np.testing.assert_allclose(
        float(term_a.log_prob(physical, absent._data_args)),
        float(term_r.log_prob(physical, removed._data_args)),
        rtol=TERM_RTOL,
    )


def test_the_profiled_mass_likelihood_equals_that_of_the_removed_data(case):
    absent, removed = _absent(case, profile_mass=True), _removed(case, profile_mass=True)
    physical = fixtures.physical_params(absent)
    np.testing.assert_allclose(
        float(build_profiled_loglikelihood_fn(absent)(physical, absent._data_args)),
        float(build_profiled_loglikelihood_fn(removed)(physical, removed._data_args)),
        rtol=TERM_RTOL,
    )


def test_the_map_fit_equals_the_fit_of_the_removed_data(case):
    absent, removed = _absent(case).run("map"), _removed(case).run("map")
    assert set(absent.params) == set(removed.params)
    for name, value in absent.params.items():
        np.testing.assert_allclose(
            np.asarray(value), np.asarray(removed.params[name]), rtol=MAP_RTOL, err_msg=name
        )


def test_variational_inference_ignores_the_numbers_at_absent_positions(case):
    """The same fit with other finite numbers at the absent positions gives the same draws."""
    _, _, _, data, _, _ = case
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
    kind, full, _, data, noise, presence = case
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
    kind, full, _, data, noise, presence = case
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

    kind, full, _, data, noise, presence = case
    with pytest.raises(ValueError, match="user-supplied likelihood"):
        Fitter(
            full,
            data,
            noise,
            data_type=kind,
            presence=presence,
            likelihood=GaussianLikelihood(channel="spec_fnu", fnu_obs=data, fnu_err=noise),
        )
