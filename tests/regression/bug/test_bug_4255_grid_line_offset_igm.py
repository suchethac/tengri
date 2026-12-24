# SPDX-License-Identifier: BSD-3-Clause
"""The nebular grid reads lines as the exact path does, velocity offset and IGM included (#4255).

``eline_delta_v_kms`` moves every line off the systemic redshift, and Lyman alpha sits on
the step of the mean-IGM curve, where a few hundred km/s decide whether the line is absorbed
at all. A line read as its node spike differed from the exact path by up to 10% next to the
break and did not follow the offset across a filter edge. Both kinds of grid (per Q_H, used
by CLOUDY and composite Cue, and per age, the default Cue one) are held to the exact path.
"""

from __future__ import annotations

from functools import cache

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, FeaturePrecomp, Fixed, SEDModel, WavePrecomp
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.regression_bug

#: Bands that hold Lyman alpha, observed at 8510 A at z = 6 and 10940 A at z = 8.
_BANDS = {6.0: ("hsc_i", "sdss_z", "hsc_z"), 8.0: ("hsc_y", "jwst_f115w")}
_PARAMS = {"sfh_delayed_log_total_mass": jnp.asarray(10.0)}
#: Largest grid/exact departure in a band.
_RTOL = 1e-3
#: hsc_i at z = 6 holds little more than the break: there the sub-band quadrature of the
#: nebular continuum under the IGM leaves about 2e-3, with or without the lines.
_RTOL_AT_BREAK = 3e-3


def _assert_agree(ratio, z):
    tol = np.array([_RTOL_AT_BREAK if band == "hsc_i" else _RTOL for band in _BANDS[z]])
    print(f"grid/exact in {_BANDS[z]}: {ratio}")
    assert np.all(np.abs(ratio - 1.0) <= tol), f"grid/exact in {_BANDS[z]}: {ratio}"


@cache
def _flux(ssp, kind, z, delta_v, igm, grid, dust="none"):
    neb = {"type": "cloudy" if kind == "cloudy" else "cue", "all_params": Fixed(DEFAULT)}
    if kind == "composite":
        neb["ionizing_combine"] = "composite"
    model = SEDModel.build(
        ssp_data=ssp.value,
        observation=Observation(photometry=Photometry.from_names(list(_BANDS[z]))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb=neb,
        dust_attenuation={"type": "none"}
        if dust == "none"
        else {"type": dust, "law": "calzetti", "all_params": Fixed(DEFAULT)},
        igm={"type": igm},
        redshift=Fixed(z),
        eline_delta_v_kms=Fixed(delta_v),
        approx=(WavePrecomp(), FeaturePrecomp(n_grid=4)) if grid else None,
    )
    return np.asarray(model.predict_photometry(_PARAMS), dtype=np.float64)


class _Hashable:
    """The session SSP fixture as a cache key."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return self.value is other.value

    def __hash__(self):
        return id(self.value)


@pytest.mark.parametrize("delta_v", [0.0, 500.0, -500.0])
@pytest.mark.parametrize("z", [6.0, 8.0])
@pytest.mark.parametrize("kind", ["cloudy", "composite", "per_age"])
def test_grid_matches_the_exact_path_next_to_lyman_alpha(ssp_data_fsps, kind, z, delta_v):
    ssp = _Hashable(ssp_data_fsps)
    ratio = _flux(ssp, kind, z, delta_v, "inoue14", True) / _flux(
        ssp, kind, z, delta_v, "inoue14", False
    )
    _assert_agree(ratio, z)


@pytest.mark.parametrize("z", [6.0, 8.0])
@pytest.mark.parametrize("kind", ["cloudy", "composite", "per_age"])
def test_grid_matches_the_exact_path_with_dust_and_igm(ssp_data_fsps, kind, z):
    ssp = _Hashable(ssp_data_fsps)
    ratio = _flux(ssp, kind, z, 0.0, "inoue14", True, "two_component") / _flux(
        ssp, kind, z, 0.0, "inoue14", False, "two_component"
    )
    _assert_agree(ratio, z)


@pytest.mark.parametrize("delta_v", [0.0, 300.0])
@pytest.mark.parametrize("kind", ["cloudy", "composite"])
def test_grid_screens_a_line_as_the_exact_path_does(ssp_data_fsps, kind, delta_v):
    """A dust screen is read at the line, not at the node below it (10 A spacing at Lya)."""
    ssp = _Hashable(ssp_data_fsps)
    ratio = _flux(ssp, kind, 6.0, delta_v, "inoue14", True, "two_component") / _flux(
        ssp, kind, 6.0, delta_v, "inoue14", False, "two_component"
    )
    band = _BANDS[6.0].index("hsc_i")
    print(f"grid/exact hsc_i: {ratio[band]}")
    assert abs(ratio[band] - 1.0) <= _RTOL


def test_grid_builds_under_a_screen_that_republishes_the_light(ssp_data_fsps):
    """WG00 republishes ``sed_nebular`` reddened; the grid must tabulate the unscreened light."""
    model = SEDModel.build(
        ssp_data=ssp_data_fsps,
        observation=Observation(photometry=Photometry.from_names(["hsc_i"])),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "cloudy", "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "wg00", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(1.0),
        approx=FeaturePrecomp(n_grid=4),  # WavePrecomp refuses WG00 (#4470)
    )
    assert np.all(np.isfinite(np.asarray(model.predict_photometry({}))))
