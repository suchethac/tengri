# SPDX-License-Identifier: BSD-3-Clause
"""A ``params_override`` value reaches the precomputed tables, not only the exact terms (#4373).

``Fitter(model, params_override={name: value})`` merged the value into the fixed-values
dict, while the band tables of the default ``approx="auto"`` were built from the caller's
spec, at the old value. The fit then mixed the two and nothing raised.

The data are the photometry of a model built at the new value, so the override must give
the log-likelihood of a fit on that model.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from tengri import DEFAULT, Fitter, Fixed, Parameters, SEDModel, Uniform, WavePrecomp
from tengri.forward.forward_model import ForwardModel
from tengri.inference.fitter import (
    _FIXED_VALUE_REBUILDS,
    _MAX_FIXED_VALUE_REBUILDS,
    _model_at_override_values,
)
from tengri.observation import Observation, Photometry
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.regression_bug

TORUS = {"sfh_const_log_total_mass": -10.0, "agn_log_lbol": 11.0}
STARS = {"sfh_const_log_total_mass": 10.0}


@pytest.fixture(scope="module")
def ir_obs():
    """Five smooth bands from the optical to the far infrared; no filter files."""
    shape = np.linspace(0.0, np.pi, 40)
    return Observation(
        photometry=Photometry(
            filters=tuple(
                FilterCurve(
                    wave=np.linspace(0.84 * c, 1.16 * c, 40),
                    trans=0.6 * np.sin(shape),
                    name=f"b{int(c)}",
                )
                for c in (4800.0, 9000.0, 4.6e4, 2.4e5, 1.0e6)
            )
        )
    )


def _build(ssp, obs, name, value, approx=None, tau_bc=0.5):
    """A model with ``name`` pinned at ``value``: a torus shape or a dust emission shape."""
    groups = {
        "sfh": {
            "type": "const",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(-11.0, 11.0),
        },
        "dust_attenuation": {
            "type": "two_component",
            "law": "power_law",
            "all_params": Fixed(DEFAULT),
            "tau_diff": 0.5,
            "tau_bc": tau_bc,
        },
    }
    if name == "agn_tau_skirtor":
        groups["agn"] = {
            "type": "composable",
            "all_params": Fixed(DEFAULT),
            "log_lbol": Uniform(9.0, 12.0),
            "lum_ratio": 1.0,
            "ir_frac": 0.0,
            "disc": {"type": "schartmann2005"},
            "torus": {
                "type": "skirtor",
                "all_params": Fixed(DEFAULT),
                "torus_frac": 0.4,
                "tau_skirtor": Fixed(value),
            },
            "nlr": {"type": "none"},
            "blr": {"type": "none"},
        }
    else:
        groups["dust_emission"] = {
            "type": "dl07",
            "all_params": Fixed(DEFAULT),
            "umin": Fixed(value),
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp, observation=obs, redshift=Fixed(0.1), approx=approx, **groups
        )


def _fitter(model, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(
            model, data=data, noise=0.05 * data, data_type="photometry", profile_mass=False, **kw
        )


def _loglike(fitter, params):
    return float(fitter._get_or_build_loglikelihood_fn()(params, fitter._data_args))


@pytest.mark.parametrize("built_with", [None, WavePrecomp()], ids=["exact", "tabulated"])
@pytest.mark.parametrize(
    ("name", "old", "new", "params"),
    [("agn_tau_skirtor", 5.0, 9.0, TORUS), ("dust_umin", 1.0, 10.0, STARS)],
)
def test_override_matches_a_model_built_at_the_value(
    synthetic_ssp_wide, ir_obs, name, old, new, params, built_with
):
    target = _build(synthetic_ssp_wide, ir_obs, name, new, built_with)
    caller = _build(synthetic_ssp_wide, ir_obs, name, old, built_with)
    data = np.asarray(target.predict_photometry(params))
    before = np.asarray(caller.predict_photometry(params))

    built_there = _loglike(_fitter(target, data), params)
    fitter = _fitter(caller, data, params_override={name: new})
    overridden = _loglike(fitter, params)
    unchanged = _loglike(_fitter(caller, data), params)

    assert fitter.model.approx.wave_precomp, "the default fit must be on the tables"
    assert abs(unchanged - built_there) > 1.0, "the parameter must matter for this data"
    np.testing.assert_allclose(overridden, built_there, rtol=1e-10, atol=1e-10)
    # The caller's model keeps its own value.
    assert caller.spec.get_fixed_values()[name] == old
    np.testing.assert_array_equal(np.asarray(caller.predict_photometry(params)), before)


def test_same_override_reuses_the_model_and_a_forward_model_is_rebuilt(synthetic_ssp_wide, ir_obs):
    model = _build(synthetic_ssp_wide, ir_obs, "dust_umin", 1.0, WavePrecomp())
    data = np.asarray(model.predict_photometry(STARS))
    first, second, other = (
        _fitter(model, data, params_override={"dust_umin": v}).model for v in (10.0, 10.0, 5.0)
    )
    assert first is second
    assert other is not first
    assert _fitter(model, data, params_override={"dust_umin": 1.0}).model is model
    for value in np.linspace(2.0, 4.0, 6):
        _fitter(model, data, params_override={"dust_umin": value})
    assert len(_FIXED_VALUE_REBUILDS[model]) == _MAX_FIXED_VALUE_REBUILDS

    wrapped = ForwardModel.build(sed=model, observation=ir_obs)
    rebuilt = _fitter(wrapped, data, params_override={"dust_umin": 10.0}).model
    assert rebuilt.spec.get_fixed_values()["dust_umin"] == 10.0
    assert wrapped.spec.get_fixed_values()["dust_umin"] == 1.0


def test_an_override_with_a_tied_parameter(synthetic_ssp_wide, ir_obs):
    """The tied depth follows an override of its source; an override of itself is refused."""

    def model(tau, tau_diff="dust_tau_bc"):
        spec = Parameters(
            mean_sfh_type="const",
            redshift=Fixed(0.1),
            sfh_const_log_total_mass=Uniform(9.0, 11.0),
            sfh_const_start_frac=Fixed(0.5),
            met_logzsol=Fixed(0.0),
            dust_tau_bc=Fixed(tau),
            dust_tau_diff=tau_diff,
            dust_emission="dl07",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SEDModel(spec, synthetic_ssp_wide, observation=ir_obs)

    target, caller = model(1.5), model(0.3)
    data = np.asarray(target.predict_photometry(STARS))
    built_there = _loglike(_fitter(target, data), STARS)
    only_source = _loglike(_fitter(model(1.5, Fixed(0.3)), data), STARS)
    overridden = _loglike(_fitter(caller, data, params_override={"dust_tau_bc": 1.5}), STARS)
    assert abs(only_source - built_there) > 1.0, "the tied depth must matter for this data"
    np.testing.assert_allclose(overridden, built_there, rtol=1e-10, atol=1e-10)
    for approx in ("auto", None):
        with pytest.raises(ValueError, match="tied to 'dust_tau_bc'"):
            _fitter(caller, data, params_override={"dust_tau_diff": 1.5}, approx=approx)
    with pytest.raises(ValueError, match="tied to 'dust_tau_bc'"):
        caller.with_fixed_values({"dust_tau_diff": 1.5})


def test_a_model_without_the_rebuild_seam(synthetic_ssp_wide, ir_obs):
    """No table can be involved: used as it is. A table it cannot rebuild: refused."""
    spec = _build(synthetic_ssp_wide, ir_obs, "dust_umin", 1.0).spec
    exact = SimpleNamespace(spec=spec)
    assert _model_at_override_values(exact, {"dust_umin": 10.0}, "auto") is exact
    tabulated = SimpleNamespace(spec=spec, approx_configs=(WavePrecomp(),))
    with pytest.raises(NotImplementedError, match="dust_umin"):
        _model_at_override_values(tabulated, {"dust_umin": 10.0}, "auto")
