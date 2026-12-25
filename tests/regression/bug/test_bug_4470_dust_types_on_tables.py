# SPDX-License-Identifier: BSD-3-Clause
"""Every dust attenuation type either reddens the table paths like the exact path or is
refused by them (#4470).

The Witt & Gordon (2000) curves published no transmission at the bands or pixels, and the
table projections read a missing transmission as "no dust": the photometry was unreddened
at any ``dust_tau_v``, on the path a default photometry fit takes.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import (
    DEFAULT,
    Fitter,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    SpectrumPrecomp,
    Uniform,
    WavePrecomp,
)
from tengri.config.exceptions import PrecomputeRefusal

pytestmark = pytest.mark.regression_bug

_BLOCKS = {
    "single_component": {"law": "calzetti", "tau_v": 1.0},
    "two_component": {"law": "calzetti", "tau_bc": 0.5, "tau_diff": 1.0},
    "wg00": {"tau_v": 1.0},
    "age_binned": {
        "screens": [{"law": "calzetti", "window_log_yr": (None, None)}],
        "tau_0": 1.0,
    },
}
_WAVE_OBS = jnp.linspace(4000.0, 9000.0, 300)


def _build(ssp, dust, approx=None):
    observation = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
        spectroscopy=tengri.Spectroscopy(wave_obs=_WAVE_OBS, resolution=1000.0),
    )
    return SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        dust_attenuation=dust,
        redshift=Fixed(0.05),
        approx=approx,
    )


def _dust(name, **override):
    return {"type": name, **_BLOCKS[name], **override, "other_params": Fixed(DEFAULT)}


_ROUTES = {
    "photometry": (WavePrecomp, lambda model: model.predict_photometry({})),
    "spectrum": (SpectrumPrecomp, lambda model: model.predict_spectrum({})),
}


def test_every_registered_dust_type_is_covered():
    assert set(_BLOCKS) == {row["name"] for row in tengri.list_dust_models()}


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("name", sorted(_BLOCKS))
def test_table_path_reddens_like_the_exact_path_or_refuses(ssp_data_fsps, name, route):
    config, predict = _ROUTES[route]
    exact = np.asarray(predict(_build(ssp_data_fsps, _dust(name))))
    bare = np.asarray(predict(_build(ssp_data_fsps, {"type": "none"})))
    assert np.all(exact < 0.8 * bare), "the screen does not dim the exact path"

    try:
        table_model = _build(ssp_data_fsps, _dust(name), config())
    except PrecomputeRefusal as refusal:
        assert name in str(refusal) and "approx=None" in str(refusal)
        assert name in ("age_binned", "wg00"), f"{name} lost its table support"
        return
    np.testing.assert_allclose(np.asarray(predict(table_model)), exact, rtol=5e-3)


def test_default_photometry_fit_sees_the_wg00_depth(ssp_data_fsps):
    """The model a default fit evaluates gives the exact photometry at every depth."""
    model = _build(ssp_data_fsps, _dust("wg00", tau_v=Uniform(0.3, 3.0)))
    data = np.asarray(model.predict_photometry({"dust_tau_v": 1.0}))
    fitted = Fitter(model, data=data, noise=0.05 * data, data_type="photometry").model
    for tau_v in (0.5, 3.0):
        params = {"dust_tau_v": tau_v}
        np.testing.assert_allclose(
            np.asarray(fitted.predict_photometry(params)),
            np.asarray(model.predict_photometry(params)),
            rtol=1e-10,
        )


@pytest.mark.parametrize("dust", ["age_binned", "wg00"])
@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_projection_refuses_a_screen_without_a_table(ssp_data_fsps, monkeypatch, route, dust):
    """A dust type nobody listed as table-less still cannot return unreddened light."""
    monkeypatch.setattr("tengri.forward.sed_model.DUST_MODELS_WITHOUT_TABLES", ())
    config, predict = _ROUTES[route]
    model = _build(ssp_data_fsps, _dust(dust), config())
    with pytest.raises(PrecomputeRefusal, match="publishes no transmission"):
        predict(model)
