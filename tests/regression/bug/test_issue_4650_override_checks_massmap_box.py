# SPDX-License-Identifier: BSD-3-Clause
"""An override that makes a massmap_box history fall is refused without a rebuild (#4650).

With ``approx=None`` the fitter keeps the caller's model, so no build check runs.
"""

import pytest

from tengri import DEFAULT, Fixed, ForwardModel, ParameterError, SEDModel
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug


def _build_model(ssp, obs, met_type="massmap_box", met_params=None):
    """Build a model with specified metallicity type and params."""
    if met_params is None:
        met_params = (
            {"logzsol_start": Fixed(-1.0), "logzsol_final": Fixed(0.0)}
            if met_type == "massmap_box"
            else {"logzsol": Fixed(-0.5)}
        )

    kwargs = {
        "ssp_data": ssp,
        "observation": obs,
        "met": {"type": met_type, **met_params},
        "sfh": {"type": "const", "log_total_mass": Fixed(10.0), "all_params": Fixed(DEFAULT)},
        "dust_attenuation": {
            "law": "power_law",
            "type": "two_component",
            "tau_bc": Fixed(0.0),
            "tau_diff": Fixed(0.0),
            "all_params": Fixed(DEFAULT),
        },
        "redshift": Fixed(0.0),
    }
    return SEDModel.build(**kwargs)


@pytest.mark.parametrize("fit_approx", ["auto", None], ids=["auto", "exact"])
@pytest.mark.parametrize("model_type", ["sed", "forward"], ids=["sed", "forward"])
def test_fitter_refuses_falling_history_override(
    synthetic_ssp_wide, synthetic_tophat_obs, fit_approx, model_type
):
    """A falling metallicity history override is refused for massmap_box models."""
    model = _build_model(synthetic_ssp_wide, synthetic_tophat_obs)
    fwd = (
        model
        if model_type == "sed"
        else ForwardModel.build(sed=model, observation=synthetic_tophat_obs)
    )

    flux = model.predict_photometry({})
    with pytest.raises(ParameterError, match="met_logzsol_final"):
        Fitter(
            fwd, flux, 0.1 * flux, approx=fit_approx, params_override={"met_logzsol_final": -1.5}
        )


@pytest.mark.parametrize("fit_approx", ["auto", None], ids=["auto", "exact"])
@pytest.mark.parametrize("model_type", ["sed", "forward"], ids=["sed", "forward"])
def test_fitter_allows_rising_history_override(
    synthetic_ssp_wide, synthetic_tophat_obs, fit_approx, model_type
):
    """A rising metallicity history override is accepted for massmap_box models."""
    model = _build_model(synthetic_ssp_wide, synthetic_tophat_obs)
    fwd = (
        model
        if model_type == "sed"
        else ForwardModel.build(sed=model, observation=synthetic_tophat_obs)
    )

    flux = model.predict_photometry({})
    # Rising: final > start (-1.0)
    Fitter(fwd, flux, 0.1 * flux, approx=fit_approx, params_override={"met_logzsol_final": 0.5})


@pytest.mark.parametrize("fit_approx", ["auto", None], ids=["auto", "exact"])
@pytest.mark.parametrize("model_type", ["sed", "forward"], ids=["sed", "forward"])
def test_fitter_allows_unrelated_override_on_other_model(
    synthetic_ssp_wide, synthetic_tophat_obs, fit_approx, model_type
):
    """Overrides of unrelated parameters on non-massmap_box models are accepted."""
    model = _build_model(synthetic_ssp_wide, synthetic_tophat_obs, met_type="delta")
    fwd = (
        model
        if model_type == "sed"
        else ForwardModel.build(sed=model, observation=synthetic_tophat_obs)
    )

    flux = model.predict_photometry({})
    # Override the fixed metallicity of a constant-met model
    Fitter(fwd, flux, 0.1 * flux, approx=fit_approx, params_override={"met_logzsol": 0.0})
