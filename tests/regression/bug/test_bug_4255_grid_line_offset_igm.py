# SPDX-License-Identifier: BSD-3-Clause
"""The nebular grid reads lines as the exact path does, velocity offset and IGM included (#4255).

``eline_delta_v_kms`` moves every line off the systemic redshift, and Lyman alpha sits on
the step of the mean-IGM curve, where a few hundred km/s decide whether the line is absorbed
at all. A line read as its node spike differed from the exact path by up to 10% next to the
break and did not follow the offset across a filter edge. Both kinds of grid (per Q_H, used
by CLOUDY and composite Cue, and per age, the default Cue one) are held to the exact path.
The CLOUDY cases need the real grid, which is not distributed, and skip without it. One
further CLOUDY case runs everywhere, on a synthetic grid that isolates how a line enters a
band: it has no continuum (test_bug_4568_nebular_continuum_igm.py covers that) and line
luminosities independent of age (#4569 is the age mix of the CLOUDY table).
"""

from __future__ import annotations

from functools import cache

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, FeaturePrecomp, Fixed, SEDModel, WavePrecomp
from tengri._data_setup import find_data_str
from tengri.observation import Observation, Photometry
from tests._cloudy_grid import write_synthetic_cloudy_grid

pytestmark = pytest.mark.regression_bug

#: Bands that hold Lyman alpha, observed at 8510 A at z = 6 and 10940 A at z = 8.
_BANDS = {6.0: ("hsc_i", "sdss_z", "hsc_z"), 8.0: ("hsc_y", "jwst_f115w")}
#: The real grid is built locally and is neither tracked nor downloadable.
_REAL_SKIP = pytest.mark.skipif(
    find_data_str("cloudy_grid_prsc.h5") is None,
    reason="needs cloudy_grid_prsc.h5 (scripts/convert_fsps_cloudy_grid.py; not downloadable)",
)
_CLOUDY = pytest.param("cloudy", marks=_REAL_SKIP)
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
def _flux(ssp, kind, z, delta_v, igm, grid, dust="none", bands=None):
    neb = {"type": "cloudy" if kind == "cloudy" else "cue", "all_params": Fixed(DEFAULT)}
    if ssp.cloudy_grid is not None:
        neb["grid"] = ssp.cloudy_grid
    if kind == "composite":
        neb["ionizing_combine"] = "composite"
    model = SEDModel.build(
        ssp_data=ssp.value,
        observation=Observation(photometry=Photometry.from_names(list(bands or _BANDS[z]))),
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
    """An SSP fixture, and the CLOUDY grid that goes with it, as a cache key."""

    def __init__(self, value, cloudy_grid=None):
        self.value = value
        self.cloudy_grid = cloudy_grid

    def __eq__(self, other):
        return self.value is other.value and self.cloudy_grid == other.cloudy_grid

    def __hash__(self):
        return hash((id(self.value), self.cloudy_grid))


@pytest.fixture(scope="module")
def cloudy_source(ssp_data_fsps, tmp_path_factory):
    """The SSP with a synthetic CLOUDY grid, continuum included."""
    grid = write_synthetic_cloudy_grid(tmp_path_factory.mktemp("cloudy") / "grid.h5")
    return _Hashable(ssp_data_fsps, str(grid))


@pytest.fixture(scope="module")
def cloudy_lines_source(ssp_data_fsps, tmp_path_factory):
    """The SSP with a synthetic CLOUDY grid of lines only, independent of age."""
    grid = write_synthetic_cloudy_grid(tmp_path_factory.mktemp("cloudy_lines") / "grid.h5")
    with h5py.File(grid, "r+") as f:
        f["continuum/luminosity"][...] = 0.0
        lines = f["lines/luminosity"][...]
        f["lines/luminosity"][...] = np.repeat(lines[:, :1], lines.shape[1], axis=1)
    return _Hashable(ssp_data_fsps, str(grid))


def _source(request):
    """The SSP, on the default CLOUDY grid where a CLOUDY model resolves one."""
    return _Hashable(request.getfixturevalue("ssp_data_fsps"))


@pytest.mark.parametrize("delta_v", [0.0, 500.0, -500.0])
@pytest.mark.parametrize("z", [6.0, 8.0])
@pytest.mark.parametrize("kind", [_CLOUDY, "composite", "per_age"])
def test_grid_matches_the_exact_path_next_to_lyman_alpha(request, kind, z, delta_v):
    ssp = _source(request)
    ratio = _flux(ssp, kind, z, delta_v, "inoue14", True) / _flux(
        ssp, kind, z, delta_v, "inoue14", False
    )
    _assert_agree(ratio, z)


@pytest.mark.parametrize("z", [6.0, 8.0])
@pytest.mark.parametrize("kind", [_CLOUDY, "composite", "per_age"])
def test_grid_matches_the_exact_path_with_dust_and_igm(request, kind, z):
    ssp = _source(request)
    ratio = _flux(ssp, kind, z, 0.0, "inoue14", True, "two_component") / _flux(
        ssp, kind, z, 0.0, "inoue14", False, "two_component"
    )
    _assert_agree(ratio, z)


@pytest.mark.parametrize("delta_v", [0.0, 300.0])
@pytest.mark.parametrize("kind", [_CLOUDY, "composite"])
def test_grid_screens_a_line_as_the_exact_path_does(request, kind, delta_v):
    """A dust screen is read at the line, not at the node below it (10 A spacing at Lya)."""
    ssp = _source(request)
    ratio = _flux(ssp, kind, 6.0, delta_v, "inoue14", True, "two_component") / _flux(
        ssp, kind, 6.0, delta_v, "inoue14", False, "two_component"
    )
    band = _BANDS[6.0].index("hsc_i")
    print(f"grid/exact hsc_i: {ratio[band]}")
    assert abs(ratio[band] - 1.0) <= _RTOL


def test_grid_takes_a_shifted_line_into_a_band_as_the_exact_path_does(cloudy_lines_source):
    """Lyman alpha moved 500 km/s at z = 8, on the blue edge of ``jwst_f115w``."""
    bands = ("jwst_f115w",)
    args = (cloudy_lines_source, "cloudy", 8.0, 500.0, "inoue14")
    ratio = _flux(*args, True, bands=bands) / _flux(*args, False, bands=bands)
    print(f"grid/exact in {bands}: {ratio}")
    assert np.all(np.abs(ratio - 1.0) <= _RTOL), f"grid/exact in {bands}: {ratio}"


def test_grid_builds_under_a_screen_that_republishes_the_light(cloudy_source):
    """WG00 republishes ``sed_nebular`` reddened; the grid must tabulate the unscreened light."""
    model = SEDModel.build(
        ssp_data=cloudy_source.value,
        observation=Observation(photometry=Photometry.from_names(["hsc_i"])),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "cloudy", "all_params": Fixed(DEFAULT), "grid": cloudy_source.cloudy_grid},
        dust_attenuation={"type": "wg00", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(1.0),
        approx=FeaturePrecomp(n_grid=4),  # WavePrecomp refuses WG00 (#4470)
    )
    assert np.all(np.isfinite(np.asarray(model.predict_photometry({}))))
