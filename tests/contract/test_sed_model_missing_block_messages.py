# SPDX-License-Identifier: BSD-3-Clause
"""#3725 and #3739 part 1: messages name the missing block and the setting that supplies it.

A spectroscopy-only model refuses ``mock()`` by naming the missing photometry and
the spectrum route. A joint model refuses a Fitter whose data length is not the sum
of its photometric and spectral blocks. ``predict_line_fluxes`` on a model with no
line-capable nebular backend names the ``neb`` setting that gives line fluxes, and
that exact setting is built and run here to confirm it works.
"""

from __future__ import annotations

import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, Spectroscopy, parse_groups
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.contract

_BANDS = ["des_g", "des_r", "des_i"]
_N_PIX = 20
_SFH = {
    "type": "const",
    "all_params": Fixed(DEFAULT),
    "start_gyr": Fixed(1.0),
    "end_gyr": Fixed(0.0),
}


@pytest.fixture(scope="module")
def ssp():
    return tengri.load_ssp("fsps_prsc_miles_chabrier", download=False)


def _spectroscopy():
    return Spectroscopy(wave_obs=np.linspace(4000.0, 8000.0, _N_PIX))


def _spectrum_only_model(ssp):
    obs = Observation(spectroscopy=_spectroscopy())
    spec = parse_groups(redshift=Fixed(0.2), sfh=_SFH)
    return tengri.SEDModel(spec, ssp, observation=obs)


def _joint_model(ssp):
    obs = Observation(photometry=Photometry.from_names(_BANDS), spectroscopy=_spectroscopy())
    spec = parse_groups(redshift=Fixed(0.2), sfh=_SFH)
    return tengri.SEDModel(spec, ssp, observation=obs)


def _photometry_only_model_no_neb(ssp):
    spec = parse_groups(redshift=Fixed(0.2), sfh=_SFH)
    return tengri.SEDModel(spec, ssp)


def test_mock_on_spectrum_only_model_names_missing_photometry(ssp):
    model = _spectrum_only_model(ssp)
    with pytest.raises(ValueError) as excinfo:
        model.mock(params={})
    message = str(excinfo.value)
    assert "no photometry" in message
    assert "mock_spectrum" in message
    assert "No filters set" not in message


def test_mock_without_any_observation_keeps_no_filters_message(ssp):
    spec = parse_groups(redshift=Fixed(0.2), sfh=_SFH)
    model = tengri.SEDModel(spec, ssp)
    with pytest.raises(ValueError, match="No filters set"):
        model.mock(params={})


def test_mock_spectrum_still_returns_pixel_block(ssp):
    model = _spectrum_only_model(ssp)
    mock = model.mock_spectrum(params={}, wave_obs=np.linspace(4000.0, 8000.0, _N_PIX))
    assert mock.flux_obs.shape == (_N_PIX,)


def test_fitter_refuses_photometry_only_data_for_joint_model(ssp):
    model = _joint_model(ssp)
    data = np.ones(len(_BANDS))
    with pytest.raises(ValueError) as excinfo:
        Fitter(model, data=data, noise=data)
    message = str(excinfo.value)
    assert f"{len(_BANDS)} photometric + {_N_PIX} spectral = {len(_BANDS) + _N_PIX}" in message
    assert f"length {len(_BANDS)}" in message
    assert "spectrum block is missing" in message


def test_fitter_refuses_wrong_length_joint_data(ssp):
    model = _joint_model(ssp)
    data = np.ones(len(_BANDS) + _N_PIX + 2)
    with pytest.raises(ValueError, match=f"length {len(data)}"):
        Fitter(model, data=data, noise=data)


def test_fitter_accepts_joint_length_data(ssp):
    model = _joint_model(ssp)
    data = np.ones(len(_BANDS) + _N_PIX)
    fitter = Fitter(model, data=data, noise=data, approx=None)
    assert fitter.data_type == "joint"


def test_line_flux_refusal_names_cue_configuration(ssp):
    model = _photometry_only_model_no_neb(ssp)
    with pytest.raises(ValueError) as excinfo:
        model.predict_line_fluxes({}, target_wavelengths=np.array([6564.61]))
    assert "neb={'type': 'cue'" in str(excinfo.value)


def test_named_cue_configuration_gives_line_fluxes(ssp):
    obs = Observation(photometry=Photometry.from_names(_BANDS))
    model = tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh=_SFH,
        redshift=Fixed(0.2),
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    )
    flux = np.asarray(
        model.predict_line_fluxes(
            {}, target_wavelengths=np.array([6564.61]), params_are_resolved=False
        )
    )
    assert flux.shape == (1,)
    assert np.isfinite(flux).all()
    assert flux[0] > 0.0


class _UserLikelihood:
    """A user-supplied likelihood: the library hands it the prediction, never a split."""

    name = "user_supplied"

    def log_prob(self, prediction):  # pragma: no cover - construction only
        return 0.0


def test_joint_user_likelihood_owns_data_layout(ssp):
    """A user likelihood on a joint model is not held to the built-in phot+spec layout."""
    model = _joint_model(ssp)
    data = np.ones(len(_BANDS))
    fitter = Fitter(model, data=data, noise=data, likelihood=_UserLikelihood(), approx=None)
    assert fitter.data_type == "joint"
