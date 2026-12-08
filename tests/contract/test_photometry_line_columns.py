# SPDX-License-Identifier: BSD-3-Clause
"""Emission lines in photometry: line amplitudes as columns of the bands, one line treatment.

A photometry-only fit with ``LineTreatment(mode="marginalized" | "fitted")`` scores the bands
through the same marginal kernel and scorer as the spectrum, with the lines' band responses as
design columns. The references here are computed in the test with numpy and scipy, apart from
the code under test: a dense multivariate normal for the marginal, a weighted least-squares
fit for the profile.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from tengri import Fitter, LineTreatment, Observation, SEDModel
from tengri.inference.channels import log_normalization, selected_channels
from tengri.observation.line_list import LineList
from tengri.observation.photometry_config import Photometry
from tengri.observation.spectroscopy import Spectroscopy
from tests.contract import _channel_fixtures as fixtures

pytestmark = pytest.mark.contract

SIGMA = fixtures.PHOT_LINE_PRIOR_SIGMA


def _setup(kind="phot_lines"):
    fitter = fixtures.fitter_of(kind)
    term, physical = fixtures.build_term(fitter)
    return fitter, term, physical, term.predictions(physical, fitter._data_args)


def _arrays(fitter, preds):
    return (
        np.asarray(fitter._data_args["data"]),
        np.asarray(fitter._data_args["noise"]),
        np.asarray(preds.phot_fnu),
        np.asarray(preds.eline_design),
    )


def test_marginal_equals_the_dense_multivariate_normal():
    fitter, term, physical, preds = _setup()
    data, err, model, design = _arrays(fitter, preds)
    cov = np.diag(err**2) + SIGMA**2 * design @ design.T
    expected = multivariate_normal.logpdf(data, mean=model, cov=cov)
    actual = float(term.log_prob(physical, fitter._data_args))
    assert actual == pytest.approx(expected, rel=1e-10)


def test_the_channel_carries_one_column_per_independent_line():
    fitter, term, _physical, preds = _setup()
    catalog = fitter.model.observation.line_treatment.effective_catalog
    assert preds.eline_design.shape == (len(fixtures.BANDS), catalog.n_independent)
    assert np.count_nonzero(np.any(np.asarray(preds.eline_design) != 0.0, axis=0)) > 1
    names = [c.name for c in selected_channels(fitter._data_args, term.noise)]
    assert names == ["lines"]


def test_a_line_outside_every_band_adds_a_zero_column_and_changes_nothing():
    fitter, term, physical, preds = _setup()
    design = np.asarray(preds.eline_design)
    outside = np.flatnonzero(~np.any(design != 0.0, axis=0))
    assert outside.size > 0  # Lyman alpha at z = 0.1 is in none of g, r, i
    data, err, model, _ = _arrays(fitter, preds)
    kept = np.any(design != 0.0, axis=0)
    cov = np.diag(err**2) + SIGMA**2 * design[:, kept] @ design[:, kept].T
    actual = float(term.log_prob(physical, fitter._data_args))
    assert actual == pytest.approx(multivariate_normal.logpdf(data, model, cov), rel=1e-10)


def test_the_amplitude_prior_changes_the_likelihood():
    base, term, physical, _ = _setup()
    wide = fixtures._photometry_fitter(eline="marginalized", prior_sigma=10.0 * SIGMA)
    wide_term, wide_physical = fixtures.build_term(wide)
    a = float(term.log_prob(physical, base._data_args))
    b = float(wide_term.log_prob(wide_physical, wide._data_args))
    assert a != pytest.approx(b, rel=1e-6)


def _two_line_fitter(noise=None):
    catalog = LineList.from_names(["Hbeta", "Halpha"])
    return fixtures._photometry_fitter(noise, eline="fitted", catalog=catalog, prior_sigma=SIGMA)


def test_fitted_equals_the_profile_at_the_numpy_least_squares_amplitudes():
    fitter = _two_line_fitter()
    term, physical = fixtures.build_term(fitter)
    preds = term.predictions(physical, fitter._data_args)
    data, err, model, design = _arrays(fitter, preds)
    coef, *_ = np.linalg.lstsq(design / err[:, None], (data - model) / err, rcond=None)
    for name, value in zip(fitter._eline_amplitude_names, coef, strict=True):
        physical[name] = value
    expected = norm.logpdf(data, model + design @ coef, err).sum()
    actual = float(term.log_prob(physical, fitter._data_args)) + float(
        log_normalization(fitter._data_args, term.noise)
    )
    assert actual == pytest.approx(expected, rel=1e-10)


def test_student_t_goes_through_the_scale_mixture_marginal_of_the_spectrum():
    fitter, term, physical, _ = _setup("phot_student_t_lines")
    assert term.mode_report(physical, fitter._data_args) is not None
    value = float(term.log_prob(physical, fitter._data_args))
    gaussian, gterm, gphysical, _ = _setup()
    assert np.isfinite(value)
    assert value != pytest.approx(float(gterm.log_prob(gphysical, gaussian._data_args)))


@pytest.mark.parametrize("kind", ["phot_lines", "phot_student_t_lines", "phot_lines_fitted"])
def test_eager_equals_jit_and_the_gradient_is_finite_and_nonzero(kind):
    fitter, term, physical, _ = _setup(kind)
    names = [n for n in fitter._free_names if n in physical]
    free = {n: physical[n] for n in names}

    def total(values):
        return term.log_prob({**physical, **values}, fitter._data_args)

    eager = float(total(free))
    assert float(jax.jit(total)(free)) == pytest.approx(eager, rel=1e-12)
    grad = jax.grad(total)(free)
    values = np.array([float(v) for v in grad.values()])
    assert np.all(np.isfinite(values)) and np.any(values != 0.0)


def _to_float32(tree):
    def cast(x):
        x = jnp.asarray(x)
        return x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x

    return jax.tree_util.tree_map(cast, tree)


def test_the_float32_gradient_is_finite_and_nonzero():
    fitter, term, physical, _ = _setup()
    names = [n for n in fitter._free_names if n in physical]
    free = _to_float32({n: physical[n] for n in names})
    fixed = _to_float32(physical)
    data_args = _to_float32(dict(fitter._data_args))
    grad = jax.grad(lambda v: term.log_prob({**fixed, **v}, data_args))(free)
    values = np.array([float(v) for v in grad.values()])
    assert np.all(np.isfinite(values)) and np.any(values != 0.0)


def test_a_joint_fit_records_the_decline_of_the_photometric_columns():
    observation = Observation(
        photometry=Photometry.from_names(fixtures.BANDS),
        spectroscopy=Spectroscopy(wave_obs=fixtures.WAVE_OBS),
        line_treatment=LineTreatment(mode="marginalized", catalog=LineList.default_13()),
    )
    model = SEDModel(fixtures._parameters(None), fixtures._small_ssp(), observation=observation)
    free = fixtures._reference_free(model)
    pd, pe = fixtures._perturb(model.predict_photometry(free), 0.1)
    sd, se = fixtures._perturb(model.predict_spectrum(free), 0.1)
    fitter = Fitter(
        model, jnp.concatenate([pd, sd]), jnp.concatenate([pe, se]), data_type="joint", approx=None
    )
    from tests.contract._engagement import assert_declined

    assert_declined(fitter, "line_treatment.line_columns", "no rule yet")


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"mask": jnp.array([0, 1, -1])}, "censored photometry"),
        ({"presence": jnp.array([1.0, 0.0, 1.0])}, "presence mask"),
    ],
)
def test_censored_or_absent_bands_record_a_decline_and_score_without_line_columns(kwargs, reason):
    fitter = fixtures._photometry_fitter(eline="marginalized", **kwargs)
    from tests.contract._engagement import assert_declined

    assert_declined(fitter, "line_treatment.line_columns", reason)
    assert not fitter._eline_marginalize
