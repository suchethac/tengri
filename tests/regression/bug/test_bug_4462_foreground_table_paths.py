# SPDX-License-Identifier: BSD-3-Clause
"""The Milky Way screen acts on every photometry and spectrum route alike (#4462).

Photometry through ``WavePrecomp`` lost the screen when an IGM model was set; spectra through
``SpectrumPrecomp``, and spectra on a grid passed to ``predict_spectrum``, lost it always.
Each test divides the screened prediction by the unscreened one on the same route, so the
error of the table itself cancels and only the screen is compared.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tengri import (
    DEFAULT,
    FeaturePrecomp,
    Fixed,
    Observation,
    Photometry,
    SEDModel,
    Spectroscopy,
    SpectrumPrecomp,
    Uniform,
    WavePrecomp,
    load_ssp_data,
)
from tengri._data_setup import find_data

pytestmark = pytest.mark.regression_bug

_PIN = Fixed(DEFAULT)
_NONE = {"type": "none"}
_IGM = {"type": "inoue14"}
_CUE = {"type": "cue", "ionizing_combine": "per_age", "all_params": _PIN}
_DUST = {
    "type": "two_component",
    "law": "calzetti",
    "tau_bc": Fixed(0.5),
    "tau_diff": Fixed(0.3),
    "all_params": _PIN,
}
_BANDS = ["galex_nuv", "sdss_u", "sdss_g", "sdss_r", "sdss_z"]
_EBMV = 0.1

#: Models on the tracked stellar grid, whose Lyman break is real.
_STELLAR = {
    "stars": {},
    "stars+igm": {"igm": _IGM},
    "dust": {"dust_attenuation": _DUST},
    "dust+igm": {"igm": _IGM, "dust_attenuation": _DUST},
    "single+igm": {
        "igm": _IGM,
        "dust_attenuation": {
            "type": "single_component",
            "law": "calzetti",
            "tau_v": Fixed(0.5),
            "all_params": _PIN,
        },
    },
    "patchy": {"igm": {**_IGM, "patchy": True, "all_params": _PIN}},
    "asada25": {"igm": {"type": "asada25", "all_params": _PIN}},
    "dla": {"igm": {**_IGM, "dla": {"log_n_hi": Fixed(20.5), "z": Fixed(1.5)}}},
    "agn+igm": {
        "igm": _IGM,
        "agn": {
            "type": "composable",
            "disc": {"type": "skirtor", "all_params": _PIN},
            "all_params": _PIN,
        },
    },
}
#: Models whose lines are projected separately; these need a grid without lines.
_LINES = {
    "cue": {"neb": _CUE},
    "cue+igm": {"neb": _CUE, "igm": _IGM},
    "shock+igm": {
        "neb": _CUE,
        "igm": _IGM,
        "shock": {"type": "mappings", "frac": Fixed(0.3), "all_params": _PIN},
    },
}


@pytest.fixture(scope="module")
def ssp():
    return load_ssp_data(str(find_data("ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5")))


def _model(ssp, ebmv, approx, observation, *, neb=None, redshift=1.0, **groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp,
            sfh={"type": "delayed", "all_params": _PIN},
            redshift=Fixed(redshift) if isinstance(redshift, float) else redshift,
            observation=observation,
            approx=approx,
            neb=neb or _NONE,
            foreground={"law": "cardelli", "ebmv_mw": ebmv},
            **{"dust_attenuation": _NONE, "igm": _NONE, **groups},
        )


def _photometry_screen(ssp, approx, params=None, **kwargs):
    """Screened over unscreened band flux on one route."""
    obs = Observation(photometry=Photometry.from_names(_BANDS))
    screened, clear = (
        np.asarray(_model(ssp, e, approx, obs, **kwargs).predict_photometry(params or {}))
        for e in (_EBMV, 0.0)
    )
    return screened / clear


def _assert_same_screen(ssp, params=None, *, tables=None, **kwargs):
    exact = _photometry_screen(ssp, None, params, **kwargs)
    table = _photometry_screen(ssp, tables or WavePrecomp(), params, **kwargs)
    assert np.all(exact < 0.9)
    np.testing.assert_allclose(table, exact, rtol=2e-3)


@pytest.mark.parametrize("case", _STELLAR)
def test_photometry_table_applies_the_screen(ssp, case):
    """At z = 2 the Lyman break lies inside galex_nuv."""
    _assert_same_screen(ssp, redshift=2.0, **_STELLAR[case])


def test_photometry_table_applies_the_screen_below_the_lyman_break(ssp):
    """At z = 3 galex_nuv sees only light below 912 A, which is steep inside a table cell."""
    rtol = np.where(np.array(_BANDS) == "galex_nuv", 8e-3, 2e-3)
    exact, table = (
        _photometry_screen(ssp, approx, redshift=3.0, **_STELLAR["dust+igm"])
        for approx in (None, WavePrecomp())
    )
    assert np.all(np.abs(table / exact - 1.0) < rtol)


@pytest.mark.parametrize("case", _LINES)
def test_photometry_table_applies_the_screen_to_lines(synthetic_ssp_wide, case):
    _assert_same_screen(synthetic_ssp_wide, redshift=2.0, **_LINES[case])


@pytest.mark.parametrize("case", ["cue", "cue+igm"])
def test_the_default_table_pair_applies_the_screen(synthetic_ssp_wide, case):
    """A Cue photometry fit uses the line table next to the band table by default."""
    _assert_same_screen(
        synthetic_ssp_wide,
        tables=(WavePrecomp(), FeaturePrecomp()),
        redshift=2.0,
        **_LINES[case],
    )


def test_photometry_table_applies_the_screen_at_a_free_redshift(ssp):
    _assert_same_screen(ssp, {"redshift": 1.37}, redshift=Uniform(0.5, 2.0), igm=_IGM)


#: IGM model, redshift, and how closely the table must follow the exact screen. The table
#: multiplies cell means, so the screen is slightly off where the light varies inside a cell:
#: 4.4e-4 in the Lyman-alpha forest, which enters the spectrum above z = 2.3, and 2.0e-3 in
#: two pixels on the damped line of the absorber, which lies at 4255 A. There the table is
#: already up to 9.7e-3 off the exact flux without any foreground (1.5e-3 of the peak).
_SPECTRUM_IGM = {
    "no-igm": (_NONE, 1.0, 1e-4),
    "inoue14": (_IGM, 1.0, 1e-4),
    "inoue14-forest": (_IGM, 3.0, 1e-3),
    "patchy": (_STELLAR["patchy"]["igm"], 3.0, 1e-3),
    "asada25": (_STELLAR["asada25"]["igm"], 3.0, 1e-3),
    "dla": ({**_IGM, "dla": {"log_n_hi": Fixed(20.5), "z": Fixed(2.5)}}, 3.0, 3e-3),
}


@pytest.mark.parametrize("case", _SPECTRUM_IGM)
def test_every_spectrum_route_applies_the_screen(ssp, case):
    """Configured spectrum, spectrum from the table, and spectrum on a grid the caller gives."""
    igm, redshift, table_rtol = _SPECTRUM_IGM[case]
    wave_obs = np.linspace(4000.0, 8000.0, 200)
    obs = Observation(spectroscopy=Spectroscopy(wave_obs=wave_obs, resolution=1000.0))
    ratio = {}
    for route, approx, grid in (
        ("exact", None, ()),
        ("table", SpectrumPrecomp(), ()),
        ("given grid", None, (wave_obs,)),
    ):
        screened, clear = (
            np.asarray(
                _model(
                    ssp, e, approx, obs, neb={"type": "ssp"}, igm=igm, redshift=redshift
                ).predict_spectrum({}, *grid)
            )
            for e in (_EBMV, 0.0)
        )
        ratio[route] = screened / clear
    assert np.all(ratio["exact"] < 0.9)
    np.testing.assert_allclose(ratio["table"], ratio["exact"], rtol=table_rtol)
    np.testing.assert_allclose(ratio["given grid"], ratio["exact"], rtol=1e-6)
