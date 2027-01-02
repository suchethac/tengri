# SPDX-License-Identifier: BSD-3-Clause
"""A fitted or marginalized line column has the shape of the line the model renders.

The amplitudes are additive corrections to the model's own lines, so column ``k`` must be the
spectrum a unit-flux line ``k`` has after ``render_nebular_lines`` and the instrument-only leg
of the forward model. The model here is the Cue nebular model with no dust, so the rendered
lines are exactly ``amplitude x column`` and the comparison has no physics in it.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    load_ssp_data,
)
from tengri.cosmology import luminosity_distance
from tengri.observation.eline_marginalization import (
    line_kinematics_at,
    match_model_lines,
    model_line_prior,
)
from tengri.utils.band_projection import BandSpec, line_band_weights
from tengri.utils.filter_convention import FilterConvention
from tengri.utils.physics_constants import C_AA
from tests._line_columns import line_columns

pytestmark = pytest.mark.contract

_SSP = "data/fsps_prsc_miles_chabrier.h5"
_CUE = "data/cue_weights.npz"
_Z = 0.05
_WAVE_OBS = np.arange(3600.0, 9800.0, 0.8)
_PARAMS = {
    "sfh_dpl_log_total_mass": 9.0,
    "sfh_dpl_tau_gyr": 2.0,
    "sfh_dpl_alpha": 2.0,
    "sfh_dpl_beta": 2.0,
    "sfh_dpl_age_frac": 0.7,
    "dust_tau_bc": 0.0,
    "dust_tau_diff": 0.0,
}


@pytest.fixture(scope="module")
def ssp():
    if not Path(_SSP).is_file() or not Path(_CUE).is_file():
        pytest.skip("SSP grid or Cue weights not present")
    return load_ssp_data(_SSP)


def _model(ssp, *, nebular_lines, igm=None):
    obs = Observation(
        photometry=Photometry.from_names(["des_g", "des_r", "des_z"]),
        spectroscopy=Spectroscopy(
            wave_obs=jnp.asarray(_WAVE_OBS), resolution=3000.0, nebular_lines=nebular_lines
        ),
    )
    extra = {} if igm is None else {"igm": {"type": igm}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh={"type": "dpl", "all_params": FREE},
            dust_attenuation={"type": "two_component", "law": "calzetti", "all_params": FREE},
            neb={
                "type": "cue",
                "ionizing_combine": "per_age",
                "all_params": Fixed(DEFAULT),
                "publish_line_fraction": True,
            },
            redshift=Fixed(_Z),
            **extra,
        )


@pytest.fixture(scope="module", params=[None, "inoue14"], ids=["no_igm", "igm"])
def rendered(request, ssp):
    """The model's own lines, its published line table, and the columns at those lines."""
    on = _model(ssp, nebular_lines=True, igm=request.param)
    off = _model(ssp, nebular_lines=False, igm=request.param)
    params = {k: jnp.asarray(_PARAMS[k]) for k in on.spec.free_params}
    full = {**dict(on.spec.get_fixed_values()), **params}
    state = on.predict_state(params)
    lam = np.asarray(on._nebular_backend.published_line_wavelengths())
    sigma, delta_v = line_kinematics_at({}, {}, on.observation, lam)
    lines_only = np.asarray(on.predict_observables(params).spec_fnu) - np.asarray(
        off.predict_observables(params).spec_fnu
    )
    index, matched = match_model_lines(lam, lam)
    mean = model_line_prior(
        state.derived["log_line_lums_attenuated"],
        index,
        matched,
        lam,
        _Z,
        jnp.asarray(luminosity_distance(_Z)).reshape(()),
        1.0,
        0.3,
    ).prior_mean
    columns = np.asarray(on.line_design({}, jnp.asarray(lam), sigma, delta_v, fixed_values=full))
    return on, state, lam, lines_only, np.asarray(mean), columns


def test_the_forward_state_is_on_the_rest_grid_the_columns_use(rendered):
    model, state, *_ = rendered
    assert state.wave.shape == model._rest_wavelength.shape
    assert bool(jnp.all(state.wave == model._rest_wavelength))


def test_amplitude_times_column_is_the_model_line(rendered):
    """The model's lines are the sum of the model-line amplitudes times the columns.

    Without dust the lines are rendered unattenuated, so the two sides are the same lines through
    the same projection: they agree to round-off (measured 2.4e-14 of the peak without an IGM).
    With an IGM the model sends its lines through the IGM branch of the projection and multiplies
    them by the transmission, which is 1 to 1e-10 at the catalog lines (measured 3e-10 of the
    peak); the bound is 1e-8.
    """
    _, _, _, lines_only, mean, columns = rendered
    assert np.abs(lines_only).max() > 0
    np.testing.assert_allclose(
        columns @ mean, lines_only, rtol=0, atol=1e-8 * np.abs(lines_only).max()
    )


def test_a_fit_of_the_model_lines_recovers_their_amplitudes(rendered):
    """Fitting the lines-only spectrum with the columns returns the model amplitudes.

    Only the six strongest lines are fitted, so the weaker lines blended into their wings
    move the amplitudes (measured 1.8e-3 at most); the bound is 5e-3.
    """
    _, _, _, lines_only, mean, columns = rendered
    strong = np.argsort(np.abs(columns * mean).max(axis=0))[-6:]  # lines on the grid
    scale = np.abs(lines_only).max()  # F_nu is ~1e-27: scale it up for the least squares
    fit, *_ = np.linalg.lstsq(
        columns[:, strong] * mean[strong] / scale, lines_only / scale, rcond=None
    )
    np.testing.assert_allclose(fit, 1.0, rtol=5e-3)


_C_KMS = 299792.458


@pytest.mark.parametrize("delta_v", [0.0, 250.0, -300.0])
def test_a_conserving_column_integrates_to_one(delta_v):
    """The column of an interior line integrates to 1 over wavelength, shifted or not."""
    wave = np.linspace(4000.0, 7500.0, 3000)
    column = np.asarray(
        line_columns(jnp.asarray(wave), jnp.array([4862.68]), 1500.0, _Z, 80.0, delta_v)
    )
    assert float(np.sum(column[:, 0] * np.gradient(wave))) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("delta_v", [0.0, 250.0, -300.0])
def test_the_unit_luminosity_is_the_inverse_of_the_prior_conversion(delta_v):
    """A unit amplitude is the luminosity 4 pi c / lambda_obs^2 at d_L = 1 (model_line_prior)."""
    lam = np.array([4862.68, 6564.61])
    center = lam * (1.0 + _Z) * (1.0 + delta_v / _C_KMS)
    unit = np.log10(4.0 * np.pi * C_AA / center**2)
    mean = model_line_prior(
        jnp.asarray(unit), np.arange(2), np.ones(2), lam, _Z, 1.0, 1.0, 0.3, delta_v_kms=delta_v
    ).prior_mean
    np.testing.assert_allclose(np.asarray(mean), 1.0, rtol=1e-12)


@pytest.mark.parametrize("delta_v", [0.0, 250.0])
@pytest.mark.parametrize("sigma", [0.0, 80.0, 400.0])
def test_the_unit_luminosity_is_the_band_projection_jacobian(sigma, delta_v):
    """``per_hz`` x unit L x (1+z) / 4 pi equals the per-Angstrom band weight."""
    lam = np.array([4862.68, 6564.61])
    filt_wave = np.array([3000.0, 3001.0, 9000.0, 9001.0])
    spec = BandSpec(
        filters=([filt_wave], [np.array([0.0, 1.0, 1.0, 0.0])]),
        convention=FilterConvention.BESSELL,
        n_subbands=None,
        lyc_gate=False,
    )
    kwargs = {"sigma_kms": np.full(2, sigma), "delta_v_kms": np.full(2, delta_v)}
    per_hz = np.asarray(line_band_weights(lam, spec, _Z, per_hz=True, **kwargs))
    per_angstrom = np.asarray(line_band_weights(lam, spec, _Z, per_hz=False, **kwargs))
    center = lam * (1.0 + _Z) * (1.0 + delta_v / _C_KMS)
    unit_luminosity = 4.0 * np.pi * C_AA / center**2
    np.testing.assert_allclose(
        per_hz * unit_luminosity[:, None] * (1.0 + _Z) / (4.0 * np.pi), per_angstrom, rtol=1e-10
    )
