# SPDX-License-Identifier: BSD-3-Clause
"""Line fluxes and ratios carry the Milky Way foreground, as the photometry does (#4624).

Every route to a line flux is compared with the extinction curve at the line's observed
wavelength, and a model with a foreground refuses line data that do not say whether they
are already corrected for it.
"""

from __future__ import annotations

import dataclasses
import functools

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FREE,
    FeaturePrecomp,
    Fitter,
    Fixed,
    ForwardModel,
    LineList,
    SEDModel,
    Uniform,
    WavePrecomp,
)
from tengri.components.dust.foreground import foreground_transmission
from tengri.config.exceptions import ParameterError
from tengri.observation import LineFluxData, LineRatioData, Observation, Photometry
from tengri.observation.data import Data
from tengri.observation.line_measurement import default_line_defs

pytestmark = pytest.mark.regression_bug

_Z = 0.5
_FOREGROUND = {"ebmv_mw": 0.1, "rv": 2.8, "law": "fitzpatrick99"}
_NAMES = ("OII_3729", "Hbeta", "Halpha")
_LINES = LineFluxData.from_dict({n: (1e-16, 1e-17) for n in _NAMES}, mw_corrected=False)
_WAVES = np.asarray(_LINES.wavelengths, dtype=np.float64)
_PARAMS = {"sfh_delayed_log_total_mass": jnp.asarray(10.0)}
_BANDS = ["sdss_g", "sdss_r", "sdss_i"]
_CUE = {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)}


def _curve(waves=_WAVES, z=_Z):
    """Transmission of the declared foreground at the observed line wavelengths."""
    law = _FOREGROUND
    wave_obs = jnp.asarray(waves) * (1.0 + z)
    return np.asarray(foreground_transmission(wave_obs, law["ebmv_mw"], law["rv"], law["law"]))


def _model(ssp, *, screened=True, neb=_CUE, approx=None, lines=None, ratios=None, **groups):
    if screened:
        groups["foreground"] = _FOREGROUND
    return SEDModel.build(
        ssp_data=ssp,
        observation=Observation(
            photometry=Photometry.from_names(_BANDS), line_fluxes=lines, line_ratios=ratios
        ),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb=neb,
        redshift=Fixed(_Z),
        approx=approx,
        **groups,
    )


def _predict(model, **kwargs):
    return model.predict_line_fluxes(_PARAMS, target_wavelengths=_WAVES, **kwargs)


def _measure(model, **kwargs):
    return model.measure_line_fluxes(_PARAMS, default_line_defs(_WAVES, _NAMES), **kwargs)


_IGM = {"igm": {"type": "inoue14", "all_params": Fixed(DEFAULT)}}
_NONE = {"type": "none"}
#: route: (operator, model settings).
_ROUTES = {
    "predict": (_predict, {}),
    "predict-igm": (_predict, _IGM),
    "predict-ionizing-grid": (
        _predict,
        {
            "neb": {**_CUE, "ionizing_combine": "composite"},
            "approx": (WavePrecomp(), FeaturePrecomp(n_grid=4)),
            "lines": _LINES,
        },
    ),
    "predict-per-age-grid": (
        _predict,
        {"approx": (WavePrecomp(), FeaturePrecomp(n_grid=4)), "lines": _LINES},
    ),
    "measure": (_measure, {}),
    "measure-window-table": (functools.partial(_measure, approx=True), {"neb": _NONE}),
}


@pytest.mark.parametrize("route", _ROUTES)
def test_line_fluxes_follow_the_extinction_curve(ssp_data_fsps, route):
    operator, settings = _ROUTES[route]
    screened = operator(_model(ssp_data_fsps, **settings))
    bare = operator(_model(ssp_data_fsps, screened=False, **settings))

    assert np.all(np.asarray(bare) != 0.0)
    np.testing.assert_allclose(np.asarray(screened) / np.asarray(bare), _curve(), rtol=1e-4)


@pytest.mark.parametrize("operator", [_predict, _measure])
def test_the_foreground_can_be_left_off(ssp_data_fsps, operator):
    bare = operator(_model(ssp_data_fsps, screened=False))
    np.testing.assert_allclose(
        operator(_model(ssp_data_fsps), foreground=False), np.asarray(bare), rtol=1e-6
    )


@pytest.mark.parametrize("route", ["predict-ionizing-grid", "predict-per-age-grid"])
def test_grid_served_lines_equal_the_exact_lines(ssp_data_fsps, route):
    """The foreground adds nothing to the difference between a grid and the exact lines."""
    _, settings = _ROUTES[route]

    def grid_over_exact(screened):
        fast = _model(ssp_data_fsps, screened=screened, **settings)
        assert fast._nebular_grid_table is not None
        exact = _model(ssp_data_fsps, screened=screened, **{**settings, "approx": None})
        return np.asarray(_predict(fast)) / np.asarray(_predict(exact))

    screened = grid_over_exact(True)
    np.testing.assert_allclose(screened, 1.0, rtol=2e-3)
    np.testing.assert_allclose(screened, grid_over_exact(False), rtol=1e-5)


@pytest.mark.parametrize("log_space", [False, True])
def test_line_ratios_follow_the_extinction_curve(ssp_data_fsps, log_space):
    data = LineRatioData.from_dict(
        {("Halpha", "Hbeta"): (3.0, 0.1)}, log_space=log_space, mw_corrected=False
    )
    corrected = dataclasses.replace(data, mw_corrected=True)
    model = _model(ssp_data_fsps)
    intrinsic = float(_model(ssp_data_fsps, screened=False).predict_line_ratios(_PARAMS, data)[0])
    _, hbeta, halpha = _curve()
    reddening = halpha / hbeta

    assert reddening > 1.05
    expected = intrinsic + np.log10(reddening) if log_space else intrinsic * reddening
    assert float(model.predict_line_ratios(_PARAMS, data)[0]) == pytest.approx(expected, rel=1e-4)
    assert float(model.predict_line_ratios(_PARAMS, corrected)[0]) == pytest.approx(
        intrinsic, rel=1e-5
    )


_DUST = {
    "dust_attenuation": {
        "type": "two_component",
        "law": "power_law",
        "all_params": Fixed(DEFAULT),
        "tau_diff": Uniform(0.0, 2.0),
    }
}
_TRUTH = {**_PARAMS, "dust_tau_diff": jnp.asarray(0.7)}


@pytest.mark.parametrize("channel", ["line_fluxes", "line_ratios"])
@pytest.mark.parametrize("neb", [_CUE, _NONE], ids=["catalog", "measured"])
def test_corrected_and_uncorrected_data_give_the_same_mode(ssp_data_fsps, neb, channel):
    """One galaxy, its lines given as observed or corrected with the same curve."""
    if channel == "line_ratios" and neb is _NONE:
        pytest.skip("line ratios need a discrete line catalog")
    truth_model = _model(ssp_data_fsps, neb=neb, **_DUST)
    phot = np.asarray(truth_model.predict_photometry(_TRUTH))
    if neb is _CUE:
        observed = np.asarray(truth_model.predict_line_fluxes(_TRUTH, target_wavelengths=_WAVES))
    else:
        observed = np.asarray(
            truth_model.measure_line_fluxes(_TRUTH, default_line_defs(_WAVES, _NAMES))
        )

    def fit(mw_corrected):
        fluxes = observed / _curve() if mw_corrected else observed
        if channel == "line_fluxes":
            errors = 0.02 * np.abs(fluxes)
            data = {
                "lines": dataclasses.replace(
                    _LINES,
                    fluxes=jnp.asarray(fluxes),
                    errors=jnp.asarray(errors),
                    mw_corrected=mw_corrected,
                )
            }
        else:
            ratio = fluxes[2] / fluxes[1]
            data = {
                "ratios": LineRatioData.from_dict(
                    {("Halpha", "Hbeta"): (ratio, 0.01 * ratio)}, mw_corrected=mw_corrected
                )
            }
        model = _model(ssp_data_fsps, neb=neb, **data, **_DUST)
        post = Fitter(model, phot, 0.2 * phot, approx=None).run("map", verbose=False)
        return {k: float(np.ravel(np.asarray(post.params[k]))[0]) for k in _TRUTH}

    as_observed, corrected = fit(False), fit(True)
    for name, truth in _TRUTH.items():
        assert as_observed[name] == pytest.approx(corrected[name], abs=2e-3), name
        assert as_observed[name] == pytest.approx(float(truth), abs=0.02), name


def test_unstated_line_data_are_refused_with_a_foreground(ssp_data_fsps):
    unstated = dataclasses.replace(_LINES, mw_corrected=None)
    ratios = LineRatioData.from_dict({("Halpha", "Hbeta"): (3.0, 0.1)})

    with pytest.raises(ParameterError, match=r"line_fluxes do not say.*mw_corrected=False"):
        _model(ssp_data_fsps, lines=unstated)
    with pytest.raises(ParameterError, match=r"line_ratios do not say.*mw_corrected=False"):
        _model(ssp_data_fsps, ratios=ratios)
    with pytest.raises(ParameterError, match="line_ratios do not say"):
        _model(ssp_data_fsps).predict_line_ratios(_PARAMS, ratios)
    # Nothing to state without a foreground.
    _model(ssp_data_fsps, screened=False, lines=unstated, ratios=ratios)


def test_per_galaxy_line_data_state_what_the_observation_states(ssp_data_fsps):
    model = _model(ssp_data_fsps, lines=_LINES)
    phot = np.ones(3)

    def fitter(mw_corrected):
        lines = dataclasses.replace(_LINES, mw_corrected=mw_corrected)
        return Fitter(model, phot, phot, line_flux_data=lines, approx=None)

    fitter(False)
    with pytest.raises(ParameterError, match="do not say"):
        fitter(None)
    with pytest.raises(ParameterError, match="line_fluxes state False"):
        fitter(True)


def test_a_data_record_states_the_correction_of_its_lines(ssp_data_fsps):
    observation = Observation(
        photometry=Photometry.from_names(_BANDS), lines=LineList.from_names(["Halpha"])
    )
    sed = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=observation,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb=_CUE,
        redshift=Fixed(_Z),
        foreground=_FOREGROUND,
    )
    forward = ForwardModel.build(sed=sed, observation=observation)
    halpha = _WAVES[2:]
    phot = np.asarray(sed.predict_photometry(_PARAMS))
    flux = float(sed.predict_line_fluxes(_PARAMS, target_wavelengths=halpha)[0])

    def mode(value, **stated):
        record = Data(
            photometry=(phot, 0.5 * phot), lines={"Halpha": (value, 0.01 * value)}, **stated
        )
        post = forward.fit(record, method="map", approx=None, verbose=False)
        return float(np.ravel(np.asarray(post.params["sfh_delayed_log_total_mass"]))[0])

    with pytest.raises(ParameterError, match="lines_mw_corrected"):
        mode(flux)
    assert mode(flux, lines_mw_corrected=False) == pytest.approx(10.0, abs=5e-3)
    corrected = flux / float(_curve(halpha)[0])
    assert mode(corrected, lines_mw_corrected=True) == pytest.approx(10.0, abs=5e-3)
