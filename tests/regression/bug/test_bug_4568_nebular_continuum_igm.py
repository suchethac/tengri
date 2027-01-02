# SPDX-License-Identifier: BSD-3-Clause
"""The nebular grid weights the IGM by the continuum inside each band (#4568).

The grid holds the continuum of a band as five chunks. Reading the IGM at the five chunk
wavelengths does not resolve the Lyman-alpha step: on a synthetic CLOUDY grid at z = 6 the
continuum came out 25% low in hsc_i, and 29% low behind dust. The continuum alone is the
difference between two models whose grids differ only in it.
"""

from __future__ import annotations

from functools import cache

import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, FeaturePrecomp, Fixed, SEDModel, Uniform, WavePrecomp
from tengri.observation import Observation, Photometry
from tests._cloudy_grid import write_synthetic_cloudy_grid

pytestmark = pytest.mark.regression_bug

_BANDS = ("hsc_i", "sdss_z", "hsc_z")
_DEPTHS = {"two_component": {"tau_bc": 0.5, "tau_diff": 0.3}, "single_component": {"tau_v": 0.8}}
_PARAMS = {"sfh_delayed_log_total_mass": jnp.asarray(10.0)}


class _Hashable:
    """An SSP fixture and synthetic CLOUDY grid as a cache key."""

    def __init__(self, value, cloudy_grid):
        self.value = value
        self.cloudy_grid = cloudy_grid

    def __eq__(self, other):
        return self.value is other.value and self.cloudy_grid == other.cloudy_grid

    def __hash__(self):
        return hash((id(self.value), self.cloudy_grid))


@cache
def _flux(ssp, z, igm, table, dust):
    model = SEDModel.build(
        ssp_data=ssp.value,
        observation=Observation(photometry=Photometry.from_names(list(_BANDS))),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
        neb={
            "type": "cloudy",
            "all_params": Fixed(DEFAULT),
            "grid": ssp.cloudy_grid,
        },
        dust_attenuation=(
            {"type": "none"}
            if dust is None
            else {"type": dust, "law": "calzetti", "all_params": Fixed(DEFAULT), **_DEPTHS[dust]}
        ),
        igm={"type": igm},
        redshift=Fixed(z),
        eline_delta_v_kms=Fixed(0.0),
        approx=(WavePrecomp(), FeaturePrecomp(n_grid=4)) if table else None,
    )
    return np.asarray(model.predict_photometry(_PARAMS), dtype=np.float64)


@pytest.fixture(scope="module")
def cloudy_continuum_and_lines(ssp_data_fsps, tmp_path_factory):
    """Synthetic CLOUDY grids with and without continuum."""
    tmp_root = tmp_path_factory.mktemp("cloudy_continuum_igm")
    full = write_synthetic_cloudy_grid(tmp_root / "full.h5")
    lines = write_synthetic_cloudy_grid(tmp_root / "lines.h5")
    with h5py.File(lines, "r+") as grid:
        grid["continuum/luminosity"][...] = 0.0
    return _Hashable(ssp_data_fsps, str(full)), _Hashable(ssp_data_fsps, str(lines))


def _continuum_ratio(full, lines, igm, dust=None):
    table_full = _flux(full, 6.0, igm, True, dust)
    exact_full = _flux(full, 6.0, igm, False, dust)
    table_lines = _flux(lines, 6.0, igm, True, dust)
    exact_lines = _flux(lines, 6.0, igm, False, dust)
    table_continuum = table_full - table_lines
    exact_continuum = exact_full - exact_lines
    return table_continuum / exact_continuum


@pytest.mark.parametrize("dust", [None, "two_component", "single_component"])
@pytest.mark.parametrize("igm", ["inoue14", "none"])
def test_grid_continuum_matches_the_exact_path(cloudy_continuum_and_lines, igm, dust):
    """The table and the exact path agree in the bands around the Lyman break at z = 6."""
    ratio = _continuum_ratio(*cloudy_continuum_and_lines, igm, dust)
    assert np.all(np.abs(ratio - 1.0) <= 1e-3), f"grid/exact in {_BANDS}: {ratio}"


def test_grid_continuum_shape_is_the_one_at_the_center_of_both_axes(ssp_data_fsps, tmp_path):
    """The table's one continuum shape is the middle node's in logU and in logZ_gas.

    The slope of this grid's continuum changes with both, so a shape from another node gives
    another IGM factor at the middle node, where the table is otherwise exact.
    """
    flux = {}
    # Four nodes per axis: the middle one is the third, two thirds of the way up each prior.
    params = {"neb_logU": jnp.asarray(-2.0), "neb_logZ_gas": jnp.asarray(-0.3)}
    for content in ("full", "lines"):
        path = write_synthetic_cloudy_grid(tmp_path / f"{content}.h5")
        with h5py.File(path, "r+") as grid:
            cont = grid["continuum"]
            log_wave = np.log10(cont["wavelength"][...] / 1216.0)
            slope = 4.0 * (cont["axes/log_met"][...][:, None, None, None] + 0.3) + 4.0 * (
                cont["axes/log_U"][...][None, None, :, None] + 2.0
            )
            cont["luminosity"][...] *= 0.0 if content == "lines" else 10.0 ** (slope * log_wave)
        for approx in (None, (WavePrecomp(), FeaturePrecomp(n_grid=4))):
            model = SEDModel.build(
                ssp_data=ssp_data_fsps,
                observation=Observation(photometry=Photometry.from_names(list(_BANDS))),
                sfh={"type": "delayed", "all_params": Fixed(DEFAULT), "log_total_mass": FREE},
                neb={
                    "type": "cloudy",
                    "all_params": Fixed(DEFAULT),
                    "grid": str(path),
                    "logU": Uniform(-4.0, -1.0),
                    "logZ_gas": Uniform(-1.3, 0.2),
                },
                dust_attenuation={"type": "none"},
                igm={"type": "inoue14"},
                redshift=Fixed(6.0),
                eline_delta_v_kms=Fixed(0.0),
                approx=approx,
            )
            flux[content, approx is None] = np.asarray(
                model.predict_photometry({**_PARAMS, **params}), dtype=np.float64
            )
    table = flux["full", False] - flux["lines", False]
    exact = flux["full", True] - flux["lines", True]
    assert np.all(np.abs(table / exact - 1.0) <= 1e-2), f"grid/exact in {_BANDS}: {table / exact}"
