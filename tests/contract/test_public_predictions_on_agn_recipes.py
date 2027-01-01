# SPDX-License-Identifier: BSD-3-Clause
"""Public prediction methods must accept renamed AGN parameters."""

import inspect
import warnings

import jax
import numpy as np
import pytest

import tengri
from tengri.config.exceptions import ConfigError, UnknownParameterError
from tengri.observation import Observation, Photometry
from tengri.parameters.priors import Fixed

pytestmark = pytest.mark.contract


@pytest.fixture(scope="module", params=("agn_panchromatic", "composable_agn"))
def agn_model(request):
    """Build each public AGN recipe against the tracked FSPS/MILES SSP."""
    try:
        ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"SSP file unavailable: {exc}")
    observation = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "wise_w1"]))
    recipe = getattr(tengri.recipes, request.param)()
    return tengri.SEDModel.build(ssp_data=ssp, observation=observation, **recipe)


def _free_params(model):
    return dict(model.spec.sample(jax.random.PRNGKey(0)))


def test_recipe_predict_obs_sed_is_finite(agn_model):
    params = _free_params(agn_model)
    prediction = agn_model.predict(params)
    sed = np.asarray(prediction.obs_sed())
    wave = np.asarray(prediction.wave_obs)
    assert sed.shape == wave.shape
    assert np.all(np.isfinite(sed))
    assert np.any(sed > 0)


def test_public_prediction_methods_accept_renamed_parameter(agn_model):
    params = _free_params(agn_model)
    successful = set()
    for name, method in inspect.getmembers(type(agn_model), predicate=callable):
        if not name.startswith("predict_"):
            continue
        signature = inspect.signature(method)
        required = [
            p.name
            for p in list(signature.parameters.values())[1:]
            if p.default is inspect.Parameter.empty
            and p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if required != ["params"]:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                getattr(agn_model, name)(params)
        except UnknownParameterError:
            raise
        except (ConfigError, ValueError):
            continue
        successful.add(name)
    required = {
        "predict_line_fluxes",
        "predict_observables",
        "predict_observables_jit",
        "predict_photometry",
        "predict_sfh",
        "predict_state",
    }
    assert required <= successful


def test_prediction_rejects_retired_inclination(agn_model):
    params = _free_params(agn_model)
    with pytest.raises(UnknownParameterError, match="agn_inc_deg"):
        agn_model.predict({**params, "agn_cos_inc": 0.5}).obs_sed()


def test_fixed_inclination_recipe_predicts_finite():
    try:
        ssp = tengri.load_ssp("fsps_prsc_miles_chabrier")
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"SSP file unavailable: {exc}")
    recipe = tengri.recipes.composable_agn()
    recipe["agn"]["agn_inc_deg"] = Fixed(40.0)
    model = tengri.SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "wise_w1"])),
        **recipe,
    )
    sed = np.asarray(model.predict(_free_params(model)).obs_sed())
    assert np.all(np.isfinite(sed))
