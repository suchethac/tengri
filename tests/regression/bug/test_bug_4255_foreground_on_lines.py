# SPDX-License-Identifier: BSD-3-Clause
"""WavePrecomp puts the Milky Way foreground on emission lines as the exact path does (#4255).

The lines leave the node grid, so the foreground that multiplies the continuum has to be
applied to them at their own centers. The measure is the fast/exact ratio of the nebular
light (the band minus the same model without nebular emission) with the screen over the same
ratio without it, which removes the approximations the two paths differ by anyway. The
stellar continuum under an IGM is a separate matter (#4462) and is subtracted out.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, FeaturePrecomp, Fixed, SEDModel, WavePrecomp
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.regression_bug

_PARAMS = {"sfh_delayed_log_total_mass": jnp.asarray(10.0)}
_FOREGROUND = {"ebmv_mw": 0.1}
_GRID = (WavePrecomp(), FeaturePrecomp(n_grid=4))
_NEBULAR = {
    "cloudy": ({"type": "cloudy", "all_params": Fixed(DEFAULT)}, WavePrecomp()),
    "cue": ({"type": "cue", "all_params": Fixed(DEFAULT)}, WavePrecomp()),
    "composite-grid": (
        {"type": "cue", "ionizing_combine": "composite", "all_params": Fixed(DEFAULT)},
        _GRID,
    ),
    "per-age-grid": ({"type": "cue", "all_params": Fixed(DEFAULT)}, _GRID),
}
#: Without an IGM the lines of interest are optical; with patchy/DLA absorption, Lyman alpha.
_CASES = {
    "no-igm": (None, 0.05, ("sdss_g", "sdss_r")),
    "patchy": ({"type": "inoue14", "patchy": True}, 3.0, ("sdss_g", "sdss_r")),
    "dla": ({"type": "inoue14", "dla": True}, 3.0, ("sdss_g", "sdss_r")),
}


@functools.cache
def _flux(nebular, case, approx_on, screened, ssp):
    neb, approx = ({"type": "none"}, WavePrecomp()) if nebular is None else _NEBULAR[nebular]
    igm, redshift, bands = _CASES[case]
    groups = {"foreground": _FOREGROUND} if screened else {}
    if igm is not None:
        groups["igm"] = {**igm, "all_params": Fixed(DEFAULT)}
    model = SEDModel.build(
        ssp_data=ssp.data,
        observation=Observation(photometry=Photometry.from_names(list(bands))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb=neb,
        redshift=Fixed(redshift),
        approx=approx if approx_on else None,
        **groups,
    )
    return np.asarray(model.predict_photometry(_PARAMS), dtype=np.float64)


class _Hashable:
    def __init__(self, data):
        self.data = data


@pytest.fixture(scope="module")
def ssp(ssp_data_fsps):
    return _Hashable(ssp_data_fsps)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("nebular", _NEBULAR)
def test_fast_path_keeps_the_foreground_on_the_lines(ssp, nebular, case):
    def nebular_light(approx_on, screened):
        stellar = _flux(None, case, approx_on, screened, ssp)
        return _flux(nebular, case, approx_on, screened, ssp) - stellar

    ratio = {
        screened: nebular_light(True, screened) / nebular_light(False, screened)
        for screened in (False, True)
    }
    np.testing.assert_allclose(
        ratio[True] / ratio[False],
        1.0,
        rtol=2e-3,
        err_msg=f"nebular fast/exact with foreground {ratio[True]}, without {ratio[False]}",
    )
