# SPDX-License-Identifier: BSD-3-Clause
"""Emission-line columns carry the instrument's resolution at each line.

A NIRSpec grating changes R by about a factor of two end to end. The columns are projected
with the spectrum's own per-pixel resolution, so the instrumental width of a line near either
end follows the declared curve, and a fitted intrinsic width does not absorb the error. The
mock lines are the model's own columns at the true width and amplitudes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, LineTreatment, Observation, SEDModel, Spectroscopy, Uniform
from tengri.inference.batched_spectro import batched_log_likelihood
from tengri.inference.fitter import Fitter
from tengri.inference.likelihood import _build_eline_G_eff
from tengri.inference.loss_functions import build_loglikelihood_fn
from tengri.observation.batched import GalaxySpectrum, build_spectro_batches
from tengri.observation.eline_marginalization import eline_amplitude_names
from tengri.observation.line_list import LineList

pytestmark = pytest.mark.contract

_C_KMS = 299792.458
_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
_Z = 0.1
_WAVE = np.linspace(4000.0, 7500.0, 3000)
# R rises by a factor of two across the grid, as on a NIRSpec grating.
_R_CURVE = np.linspace(1000.0, 2000.0, _WAVE.size)
_LINES = ["Hbeta", "OIII_5007", "Halpha"]
_SIGMA_TRUE = 60.0
# The model renders its lines on the SSP grid, so the grid must resolve a 60 km/s line.
_N_SSP = 7000
# Measured worst relative error of the variance against its model (0.59% for H-alpha): the
# variable-R line-spread convolution is piecewise in 16 bins.
WIDTH_RTOL = 7e-3
_SIGMA_NOISE = 2.0e-19
_AMPS = {"Hbeta": 4.0e-16, "OIII_4959": 6.0e-16 / 2.98, "OIII_5007": 6.0e-16, "Halpha": 1.2e-15}


def _ssp():
    from tengri.components.stellar.sps.dsps_wrapper import SSPData

    flux = jnp.abs(jax.random.normal(jax.random.PRNGKey(0), (3, 20, _N_SSP))) * 1e-3 + 1e-5
    return SSPData(
        ssp_wave=jnp.linspace(3000.0, 10000.0, _N_SSP),
        ssp_flux=flux,
        ssp_lg_age_gyr=jnp.linspace(-1.0, 1.14, 20),
        ssp_lgmet=jnp.array([-2.0, -1.0, 0.0]),
    )


def _model(resolution, redshift=None):
    spectroscopy = Spectroscopy(wave_obs=jnp.asarray(_WAVE), resolution=resolution)
    return SEDModel.build(
        ssp_data=_ssp(),
        observation=Observation(
            spectroscopy=spectroscopy,
            line_treatment=LineTreatment(
                mode="marginalized", catalog=LineList.from_names(_LINES), prior_sigma=1.0e-14
            ),
        ),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=Fixed(_Z) if redshift is None else redshift,
        eline_sigma_kms=Uniform(0.0, 300.0),
    )


@pytest.fixture(scope="module")
def mock():
    model = _model(jnp.asarray(_R_CURVE))
    continuum = np.asarray(model.predict_spectrum({"eline_sigma_kms": 0.0}))
    catalog = model.observation.line_treatment.effective_catalog
    rest = jnp.asarray(catalog.wavelengths)
    columns = np.asarray(
        _build_eline_G_eff(
            {"eline_sigma_kms": _SIGMA_TRUE}, {"redshift": _Z}, model, rest, jnp.eye(rest.size)
        )
    )
    amps = np.array([_AMPS[name] for name in catalog.names])
    flux = continuum + columns @ amps
    flux = flux + np.random.default_rng(3343).normal(0.0, _SIGMA_NOISE, _WAVE.size)
    return model, flux


def _best_sigma(model, flux):
    fitter = Fitter(
        model,
        jnp.asarray(flux),
        jnp.full(_WAVE.size, _SIGMA_NOISE),
        data_type="spectroscopy",
        approx=None,
    )
    fn = build_loglikelihood_fn(fitter)
    grid = np.arange(20.0, 120.0, 1.0)
    values = [float(fn({"eline_sigma_kms": s}, fitter._data_args)) for s in grid]
    return float(grid[int(np.argmax(values))])


def _column_variances(design, rest):
    """Variance of each column over a window around its line, and the formula's parts."""
    out = []
    for j, lam in enumerate(rest):
        lam_obs = lam * (1.0 + _Z)
        sigma_inst = lam_obs / (_FWHM_PER_SIGMA * np.interp(lam_obs, _WAVE, _R_CURVE))
        sigma_v = lam_obs * _SIGMA_TRUE / _C_KMS
        window = np.abs(_WAVE - lam_obs) < 8.0 * np.hypot(sigma_inst, sigma_v)
        weight = design[window, j]
        center = np.sum(_WAVE[window] * weight) / np.sum(weight)
        variance = np.sum((_WAVE[window] - center) ** 2 * weight) / np.sum(weight)
        out.append((variance, sigma_inst**2, sigma_v**2))
    return np.array(out)


def test_design_columns_have_the_instrumental_width_at_each_line():
    """Each column's width follows R at its line: the declared curve, not its median.

    The projection integrates over the pixel and the rest-frame cell, which adds the same
    variance to every column; it is taken from the first line, and the others must then follow
    their own instrumental width.
    """
    model = _model(jnp.asarray(_R_CURVE))
    catalog = model.observation.line_treatment.effective_catalog
    rest = np.asarray(catalog.wavelengths)
    design = np.asarray(
        _build_eline_G_eff(
            {"eline_sigma_kms": _SIGMA_TRUE},
            {"redshift": _Z},
            model,
            jnp.asarray(rest),
            jnp.eye(rest.size),
        )
    )
    variance, inst2, vel2 = _column_variances(design, rest).T
    extra = variance[0] - inst2[0] - vel2[0]
    assert extra > 0.0
    np.testing.assert_allclose(variance, inst2 + vel2 + extra, rtol=WIDTH_RTOL)


def test_intrinsic_width_is_recovered_with_a_varying_resolution(mock):
    model, flux = mock
    assert abs(_best_sigma(model, flux) - _SIGMA_TRUE) <= 3.0


def test_the_median_resolution_biases_the_width(mock):
    """The same data fitted with the median R, the old rule, miss the width."""
    _, flux = mock
    median_model = _model(float(np.median(_R_CURVE)))
    assert abs(_best_sigma(median_model, flux) - _SIGMA_TRUE) > 10.0


def test_column_derivative_with_respect_to_redshift_matches_a_central_difference():
    """The derivative of the first moment of the columns (they move with the redshift)."""
    model = _model(jnp.asarray(_R_CURVE), redshift=Uniform(0.0, 0.5))
    rest = jnp.asarray(LineList.from_names(_LINES).wavelengths)
    wave = jnp.asarray(_WAVE)

    def moment(z):
        columns = _build_eline_G_eff(
            {"eline_sigma_kms": _SIGMA_TRUE, "redshift": z}, {}, model, rest, jnp.eye(3)
        )
        return jnp.sum(wave[:, None] * columns)

    grad = float(jax.grad(moment)(_Z))
    step = 1e-6
    difference = (float(moment(_Z + step)) - float(moment(_Z - step))) / (2.0 * step)
    assert np.isfinite(grad) and grad != 0.0
    # Measured 4e-8 relative at this step. The columns are piecewise smooth on the scale of
    # a cell of the ln-lambda lattice (#3500): 2e-6 at a step of 3e-6, 5e-5 at 1e-5 and
    # 3e-4 beyond, where the difference straddles the joins.
    assert grad == pytest.approx(difference, rel=2e-5)


def _fitted_model(redshift):
    spectroscopy = Spectroscopy(wave_obs=jnp.asarray(_WAVE), resolution=jnp.asarray(_R_CURVE))
    model = SEDModel.build(
        ssp_data=_ssp(),
        observation=Observation(
            spectroscopy=spectroscopy,
            line_treatment=LineTreatment(
                mode="fitted", catalog=LineList.from_names(_LINES), prior_sigma=1.0e-14
            ),
        ),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=redshift,
    )
    spec = model.spec.with_fixed_value("eline_sigma_kms", _SIGMA_TRUE)
    return SEDModel(spec, model.ssp_data, observation=model.observation)


def test_batched_and_per_galaxy_likelihoods_agree_with_per_pixel_resolution(mock):
    """Both paths project the lines with the per-pixel resolution, so they agree."""
    _, flux = mock
    template = _fitted_model(Uniform(0.0, 0.5))
    catalog = template.observation.line_treatment.effective_catalog
    names = eline_amplitude_names(catalog)
    amps = {n: _AMPS[n.removeprefix("eline_amp_")] for n in names}
    ivar = np.full(_WAVE.size, 1.0 / _SIGMA_NOISE**2)
    galaxy = GalaxySpectrum(wave=_WAVE, flux=flux, ivar=ivar, z=_Z, resolution=_R_CURVE)
    spec, batch, _ = build_spectro_batches([galaxy], model=template)[0]
    obs = batch.galaxy(0)
    got = float(batched_log_likelihood(template, spec)(amps, obs))

    single = _fitted_model(Fixed(_Z))
    fitter = Fitter(
        single,
        jnp.asarray(flux),
        jnp.full(_WAVE.size, _SIGMA_NOISE),
        data_type="spectroscopy",
        approx=None,
    )
    ref = float(build_loglikelihood_fn(fitter)(amps, fitter._data_args))
    assert got == pytest.approx(ref, rel=1e-8)


def test_columns_under_a_free_redshift_match_eager_and_jitted():
    """The resampling mode is decided at the model's reference redshift, traced or not.

    With a free redshift under ``resample="auto"`` a traced redshift cannot enter the decision;
    the columns use the model's own reference (the lower end of the prior), as its spectrum does.
    """
    model = _model(1500.0, redshift=Uniform(0.3, 0.5))
    rest = jnp.asarray(LineList.from_names(_LINES).wavelengths)
    eye = jnp.eye(rest.size)

    def columns(z):
        return _build_eline_G_eff({"eline_sigma_kms": 60.0, "redshift": z}, {}, model, rest, eye)

    eager = np.asarray(columns(0.4))
    jitted = np.asarray(jax.jit(columns)(0.4))
    np.testing.assert_allclose(jitted, eager, rtol=1e-10, atol=1e-10 * np.abs(eager).max())
