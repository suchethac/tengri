# SPDX-License-Identifier: BSD-3-Clause
"""``Spectroscopy(calibration=...)`` is the one calibration setting (#3547)."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Observation, Parameters, PolynomialCalibration, SEDModel, Spectroscopy, SSPData
from tengri.inference.data_term import marginal_calibration_options
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.contract

_WAVE = np.linspace(3800.0, 9000.0, 60)


def _model(calibration):
    rng = np.random.default_rng(0)
    ssp = SSPData(
        ssp_wave=jnp.logspace(3, 4.5, 200),
        ssp_flux=jnp.asarray(rng.uniform(0.5, 1.5, (4, 8, 200))),
        ssp_lg_age_gyr=jnp.linspace(-3.0, 1.1, 8),
        ssp_lgmet=jnp.linspace(-2.0, 0.3, 4),
    )
    spectroscopy = Spectroscopy(wave_obs=_WAVE, calibration=calibration)
    return SEDModel(
        Parameters(redshift=0.1, mean_sfh_type=["dpl", "field"]),
        ssp,
        observation=Observation(spectroscopy=spectroscopy),
    )


def test_a_missing_width_names_both_earlier_widths():
    with pytest.raises(ValueError, match=r"needs prior_sigma.*0\.1 for sampled.*1\.0 for marg"):
        PolynomialCalibration(order=3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"order": 0, "prior_sigma": 0.1}, "order must be at least 1"),
        ({"order": True, "prior_sigma": 0.1}, "order must be an integer"),
        ({"order": 1.5, "prior_sigma": 0.1}, "order must be an integer"),
        ({"order": 1, "prior_sigma": 0.1, "prior": "flat"}, "prior must be one of"),
        ({"order": 1, "prior_sigma": 0.0}, "finite and > 0"),
        ({"order": 1, "prior_sigma": float("nan")}, "finite and > 0"),
        (
            {"order": 1, "prior_sigma": 0.1, "prior": "scale_free", "marginalize": True},
            "takes no prior_sigma",
        ),
        ({"order": 1, "prior": "scale_free"}, "scale_free.*needs marginalize=True"),
        ({"order": 1, "prior_sigma": 0.1, "segments": (60,)}, "segments needs marginalize=True"),
        (
            {"order": 1, "prior_sigma": 0.1, "scale_prior": (0.0, 0.1)},
            "scale_prior needs marginalize=True",
        ),
        (
            {"order": 1, "prior_sigma": 0.1, "marginalize": True, "scale_window": (1.0, 2.0)},
            "scale_window needs scale_prior",
        ),
    ],
)
def test_an_unusable_setting_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        PolynomialCalibration(**kwargs)


def test_a_sampled_calibration_declares_its_coefficients_with_the_given_width():
    model = _model(PolynomialCalibration(order=2, prior_sigma=0.07))
    free = model.spec.free_params
    assert [name for name in free if name.startswith("cal_c")] == ["cal_c1", "cal_c2"]
    assert [model.spec._distributions[name].sigma for name in ("cal_c1", "cal_c2")] == [0.07, 0.07]
    assert marginal_calibration_options(model) == (False, 0, 1.0)


def test_a_marginalized_calibration_reaches_the_fitter_and_samples_nothing():
    model = _model(PolynomialCalibration(order=2, prior_sigma=0.07, marginalize=True))
    assert not [name for name in model.spec.free_params if name.startswith("cal_c")]
    assert marginal_calibration_options(model) == (True, 2, 0.07)


def test_the_removed_spellings_are_refused():
    with pytest.raises(TypeError, match="calibration_order"):
        Spectroscopy(wave_obs=_WAVE, calibration_order=2)
    ones = jnp.ones(_WAVE.size)
    with pytest.raises(TypeError, match="calibration_marginalize"):
        Fitter(_model(None), ones, ones, data_type="spectroscopy", calibration_marginalize=True)


def test_the_setting_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        PolynomialCalibration(order=2, prior_sigma=0.07).order = 3
