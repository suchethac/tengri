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

from tengri.inference.channels import log_normalization, selected_channels
from tengri.observation.line_list import LineList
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


def _joint_arrays(fitter, preds):
    """Stacked data, errors, model and design: the bands first, then the pixels."""
    n_phot = len(fixtures.BANDS)
    data = np.asarray(fitter._data_args["data"])
    err = np.asarray(fitter._data_args["noise"])
    model = np.concatenate([np.asarray(preds.phot_fnu), np.asarray(preds.spec_fnu)])
    assert data.size == model.size == n_phot + len(np.asarray(preds.spec_fnu))
    return data, err, model, np.asarray(preds.eline_design)


def _joint_setup(kind, **kw):
    fitter = fixtures.fitter_of(kind) if not kw else fixtures._joint_fitter(**kw)
    term, physical = fixtures.build_term(fitter)
    return fitter, term, physical, term.predictions(physical, fitter._data_args)


def test_joint_marginal_equals_the_dense_multivariate_normal_over_the_stacked_data():
    fitter, term, physical, preds = _joint_setup("joint_lines")
    data, err, model, design = _joint_arrays(fitter, preds)
    assert design.shape[0] == data.size
    cov = np.diag(err**2) + SIGMA**2 * design @ design.T
    expected = multivariate_normal.logpdf(data, mean=model, cov=cov)
    assert float(term.log_prob(physical, fitter._data_args)) == pytest.approx(expected, rel=1e-10)


def test_a_line_only_in_the_bands_and_one_in_both_blocks_share_one_amplitude():
    catalog = LineList.from_names(["Hbeta", "Halpha"])
    wave = np.linspace(4000.0, 6000.0, fixtures.N_PIX)  # Halpha at z = 0.1 is 7221 A: bands only
    fitter, term, physical, preds = _joint_setup(
        None, eline="marginalized", catalog=catalog, prior_sigma=SIGMA, wave_obs=wave
    )
    data, err, model, design = _joint_arrays(fitter, preds)
    n_phot = len(fixtures.BANDS)
    assert design.shape[1] == 2
    hbeta, halpha = design[:, 0], design[:, 1]
    assert np.any(hbeta[:n_phot] != 0.0) and np.any(hbeta[n_phot:] != 0.0)
    assert np.any(halpha[:n_phot] != 0.0) and not np.any(halpha[n_phot:] != 0.0)
    cov = np.diag(err**2) + SIGMA**2 * design @ design.T
    expected = multivariate_normal.logpdf(data, mean=model, cov=cov)
    assert float(term.log_prob(physical, fitter._data_args)) == pytest.approx(expected, rel=1e-10)


def test_one_amplitude_reproduces_the_line_in_both_channels():
    """A line of integrated flux A is A x the pixel profile and A x its band average."""
    from tengri.utils.filter_convention import filter_weight_np

    wave = np.linspace(4000.0, 8000.0, 4001)
    catalog = LineList.from_names(["Hgamma"])
    # The test is about the column equaling the model's own line in both channels, not about
    # resampling: point resampling of a narrow line aliases (#3693), so pixels integrate the
    # light, and a library node sits on the line (a line narrower than a node is rendered at the
    # node, which moves the integral of F_nu over wavelength by (lambda_node / lambda_line)^2 - 1,
    # #3694).
    line = float(catalog.wavelengths[0])
    fitter, _term, _physical, preds = _joint_setup(
        None,
        eline="marginalized",
        catalog=catalog,
        prior_sigma=SIGMA,
        wave_obs=wave,
        ssp=fixtures.fine_ssp(offset=line - round(line)),
        resample="conserving",
    )
    design = np.asarray(preds.eline_design)
    n_phot = len(fixtures.BANDS)
    pixels, bands = design[n_phot:, 0], design[:n_phot, 0]
    assert np.trapezoid(pixels, wave) == pytest.approx(1.0, rel=1e-6)  # unit area, per Angstrom
    model = fitter.model
    convention = model.observation.photometry.convention
    compared = 0
    for band, (fw, ft) in enumerate(zip(model.filter_waves, model.filter_trans, strict=True)):
        fw, ft = np.asarray(fw), np.asarray(ft)
        weight = ft * filter_weight_np(fw, convention)
        on_pixels = np.interp(wave, fw, weight, left=0.0, right=0.0)
        average = np.trapezoid(pixels * on_pixels, wave) / np.trapezoid(weight, fw)
        # The pixel profile carries the instrument width and the band response does not;
        # a line well inside a band averages the same.
        if bands[band] > 1e-6:
            assert bands[band] == pytest.approx(average, rel=1e-5)
            compared += 1
    assert compared >= 1, "no band holds the line: the comparison would pass vacuously"


def test_joint_fitted_equals_the_profile_at_the_numpy_least_squares_amplitudes():
    catalog = LineList.from_names(["Hbeta", "Halpha"])
    wave = np.linspace(4000.0, 6000.0, fixtures.N_PIX)
    fitter, term, physical, preds = _joint_setup(
        None, eline="fitted", catalog=catalog, prior_sigma=SIGMA, wave_obs=wave
    )
    data, err, model, design = _joint_arrays(fitter, preds)
    coef, *_ = np.linalg.lstsq(design / err[:, None], (data - model) / err, rcond=None)
    for name, value in zip(fitter._eline_amplitude_names, coef, strict=True):
        physical[name] = value
    expected = norm.logpdf(data, model + design @ coef, err).sum()
    actual = float(term.log_prob(physical, fitter._data_args)) + float(
        log_normalization(fitter._data_args, term.noise)
    )
    assert actual == pytest.approx(expected, rel=1e-10)


def test_joint_student_t_marginal_equals_the_laplace_value_computed_in_numpy():
    """The scale-mixture marginal at the penalized mode, for data with one 20-sigma outlier.

    ln L = sum ln t_nu(r_i; sigma_i) + ln N(beta; 0, Lambda) + (k/2) ln 2 pi - 1/2 ln det H,
    with H = (nu + 1)/(nu + 3) X^T Sigma^-1 X + Lambda^-1 and the mode found by BFGS from the
    Gaussian solution and from the prior mean; sigma_i^2 = err_i^2 + (f_cal m_i)^2.
    """
    from scipy.optimize import minimize
    from scipy.stats import t as student_t

    catalog = LineList.from_names(["Hbeta", "Halpha"])
    wave = np.linspace(4000.0, 6000.0, fixtures.N_PIX)
    fitter, term, physical, preds = _joint_setup(
        None,
        noise="student_t",
        eline="marginalized",
        catalog=catalog,
        prior_sigma=SIGMA,
        wave_obs=wave,
    )
    data, err, model, design = _joint_arrays(fitter, preds)
    data = data.copy()
    data[0] += 20.0 * err[0]
    nu, f_cal = float(physical["noise_dof"]), float(physical["noise_frac_cal"])
    sigma = np.sqrt(err**2 + (f_cal * model) ** 2)
    x = design * SIGMA  # coefficients in units of the prior width

    def penalized(u):
        z = (data - model - x @ u) / sigma
        return -(student_t.logpdf(z, nu).sum() - np.log(sigma).sum() + norm.logpdf(u).sum())

    gaussian_start = np.linalg.lstsq(x / sigma[:, None], (data - model) / sigma, rcond=None)[0]
    best = min(
        (
            minimize(penalized, u0, method="BFGS", tol=1e-12)
            for u0 in (gaussian_start, 0 * gaussian_start)
        ),
        key=lambda r: r.fun,
    )
    u = best.x
    z = (data - model - x @ u) / sigma
    hessian = (nu + 1.0) / (nu + 3.0) * (x / sigma[:, None]).T @ (x / sigma[:, None]) + np.eye(2)
    expected = (
        student_t.logpdf(z, nu).sum()
        - np.log(sigma).sum()
        + norm.logpdf(u).sum()
        + 0.5 * 2 * np.log(2.0 * np.pi)
        - 0.5 * np.linalg.slogdet(hessian)[1]
    )
    data_args = {**fitter._data_args, "data": jnp.asarray(data)}
    assert float(term.log_prob(physical, data_args)) == pytest.approx(expected, rel=1e-7)
    assert term.mode_report(physical, data_args) is not None


@pytest.mark.parametrize("kind", ["joint_lines", "joint_student_t_lines", "joint_lines_fitted"])
def test_joint_eager_equals_jit_and_the_gradient_is_finite_and_nonzero(kind):
    fitter, term, physical, _ = _joint_setup(kind)
    free = {n: physical[n] for n in fitter._free_names if n in physical}

    def total(values):
        return term.log_prob({**physical, **values}, fitter._data_args)

    assert float(jax.jit(total)(free)) == pytest.approx(float(total(free)), rel=1e-12)
    values = np.array([float(v) for v in jax.grad(total)(free).values()])
    assert np.all(np.isfinite(values)) and np.any(values != 0.0)


@pytest.mark.parametrize("mode", ["marginalized", "fitted"])
def test_a_censored_joint_fit_drops_the_lines_in_both_blocks_and_says_so(mode):
    from tests.contract._engagement import assert_declined

    mask = np.r_[[0, 1, 0], np.zeros(fixtures.N_PIX, dtype=int)]
    fitter = fixtures._joint_fitter(mask=mask, eline=mode, prior_sigma=SIGMA)
    assert_declined(fitter, "line_treatment.line_columns", "spectrum")
    assert not (fitter._eline_marginalize or fitter._eline_fitted or fitter._eline_band_columns)
    assert not any(name.startswith("eline_amp") for name in fitter._free_names)


def test_a_joint_fit_with_marginalized_calibration_records_a_decline():
    from tests.contract._engagement import assert_declined

    fitter = fixtures._joint_fitter(eline="marginalized", fit_kw={"calibration_marginalize": True})
    assert_declined(fitter, "line_treatment.line_columns", "calibration")


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"mask": jnp.array([0, 1, -1])}, "censored data"),
        ({"presence": jnp.array([1.0, 0.0, 1.0])}, "presence mask"),
    ],
)
def test_censored_or_absent_bands_record_a_decline_and_score_without_line_columns(kwargs, reason):
    fitter = fixtures._photometry_fitter(eline="marginalized", **kwargs)
    from tests.contract._engagement import assert_declined

    assert_declined(fitter, "line_treatment.line_columns", reason)
    assert not (fitter._eline_marginalize or fitter._eline_fitted)
