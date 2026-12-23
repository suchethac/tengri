# SPDX-License-Identifier: BSD-3-Clause
"""Data and errors that share a wrong flux unit are refused when the fit is built (#4356).

The #1495 check reads the log-probability, which stays ordinary when the errors carry the
same unit mistake as the data: chi-squared is about (S/N)^2 per band and the model is absent
from it.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tengri import FREE, Fixed, SEDModel, Uniform
from tengri.inference import Fitter
from tengri.inference.data_term import _refuse_errors_in_other_units
from tengri.inference.loss_functions import build_loss_fn

pytestmark = pytest.mark.contract

#: One microjansky in erg/s/cm^2/Hz.
_UJY = 1e-29


@pytest.fixture(scope="module")
def model(synthetic_ssp_wide_physical, synthetic_tophat_obs):
    return SEDModel.build(
        ssp_data=synthetic_ssp_wide_physical,
        observation=synthetic_tophat_obs,
        sfh={"type": "dpl", "all_params": FREE, "log_total_mass": Uniform(9.0, 12.0)},
        redshift=Fixed(0.5),
    )


@pytest.fixture(scope="module")
def mock(model):
    """Noise-free fluxes [erg/s/cm^2/Hz] and 10 % errors at one parameter point."""
    params = {name: 0.5 * sum(model.spec.get_distribution(name).bounds) for name in _free(model)}
    flux = np.asarray(model.predict_photometry(params))
    return flux, 0.1 * flux


def _free(model):
    return list(model.spec.free_params)


@pytest.mark.parametrize("profile_mass", [False, True, "auto"])
def test_microjanskys_passed_as_cgs_are_refused(model, mock, profile_mass):
    flux, err = mock
    with pytest.raises(ValueError, match="photometry errors are not in the model's units"):
        build_loss_fn(Fitter(model, flux / _UJY, err / _UJY, profile_mass=profile_mass))


@pytest.mark.parametrize("profile_mass", [False, True, "auto"])
def test_cgs_fluxes_build(model, mock, profile_mass):
    flux, err = mock
    build_loss_fn(Fitter(model, flux, err, profile_mass=profile_mass))


def _joint(n_phot):
    return SimpleNamespace(data_type="joint", n_phot=n_phot)


_PRED = {
    "phot_fnu": np.full(2, 1e-28),
    "spec_fnu": np.full(3, 1e-28),
    "line_fluxes": np.full(2, 1e-16),
}


@pytest.mark.parametrize(
    ("channel", "noise", "line_err"),
    [
        ("photometry", [1.0, 1.0, 1e-29, 1e-29, 1e-29], 1e-17),
        ("spectrum", [1e-29, 1e-29, 1.0, 1.0, 1.0], 1e-17),
        ("line fluxes", [1e-29] * 5, 1e6),
    ],
)
def test_the_wrong_channel_of_a_joint_fit_is_named(channel, noise, line_err):
    data_args = {"noise": np.array(noise), "line_flux_err": np.full(2, line_err)}
    with pytest.raises(ValueError, match=f"The {channel} errors"):
        _refuse_errors_in_other_units(_PRED, data_args, _joint(2))


def test_large_errors_and_dark_models_are_not_unit_mistakes():
    """An unconstrained band, an ignored one and a model without flux all build."""
    noise = np.array([1e-29, 1e30, np.inf, 1e-24, 1e-24])
    _refuse_errors_in_other_units(_PRED, {"noise": noise}, _joint(2))
    dark = {"phot_fnu": np.zeros(2)}
    _refuse_errors_in_other_units(dark, {"noise": np.ones(2)}, _joint(2))
