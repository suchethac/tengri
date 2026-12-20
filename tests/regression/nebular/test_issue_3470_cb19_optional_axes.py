# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for issue #3470 item 7: CB_19's optional axes join GRID_SUPPORT.

``neb_log_nH``, ``neb_co`` and ``neb_dno`` are interpolated onto the CB_19
grid's ``log_nH``, ``log_CO`` and ``dNO`` axes and clipped there by
``cloudy_cb19.py``'s ``_frac_idx`` exactly like ``neb_logU``, so they belong in
the grid-support registry. With them registered, an explicit value outside an
axis is refused at build instead of being silently clipped onto an edge node.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import jax.numpy as jnp
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry
from tengri._data_setup import package_or_env_data_path
from tengri.components.grid_support import grid_support
from tengri.components.stellar.sps.dsps_wrapper import SSPData
from tengri.config.exceptions import ParameterError
from tests._cb19_grid import write_synthetic_cb19_grid

pytestmark = pytest.mark.regression_bug

#: (public parameter name, HDF5 axis dataset) of the three optional axes.
_OPTIONAL_AXES = (
    ("neb_log_nH", "axes/log_nH"),
    ("neb_co", "axes/log_CO"),
    ("neb_dno", "axes/dNO"),
)

#: Grammar spelling of each optional axis inside ``neb={"type": "cb19", ...}``.
_GRAMMAR_KEY = {"neb_log_nH": "log_nH", "neb_co": "co", "neb_dno": "dno"}


@pytest.fixture(scope="module")
def ssp() -> SSPData:
    """Small synthetic SSP; only Q_H matters for the nebular lookup."""
    wave = jnp.logspace(2.0, 5.0, 400)
    ages_gyr = jnp.linspace(-3.0, 1.14, 15)
    lgmet = jnp.array([-4.0, -2.65, -1.3])
    flux = jnp.broadcast_to((5000.0 / wave) ** 2, (3, 15, wave.shape[0]))
    return SSPData(
        ssp_wave=wave,
        ssp_flux=jnp.abs(flux) + 1e-12,
        ssp_lg_age_gyr=ages_gyr,
        ssp_lgmet=lgmet,
    )


def _cb19_model(ssp, tmp_path: Path, monkeypatch, **axis_values):
    """A cb19 build on the synthetic grid with explicit optional-axis values."""
    grid = write_synthetic_cb19_grid(tmp_path / "cb19_templates.h5")
    monkeypatch.setattr("tengri.components.nebular.cloudy_cb19._DEFAULT_PATH", Path(grid))
    obs = Observation(photometry=Photometry.from_names(["sdss_g"]))
    return tengri.SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "const", "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "none"},
        neb={"type": "cb19", "all_params": Fixed(DEFAULT), **axis_values},
        redshift=Fixed(0.0),
    )


def test_support_is_read_from_the_grid_file():
    """The registry reports the three optional axes' extents from the grid file."""
    grid_path = package_or_env_data_path("cb19_templates.h5")
    if not grid_path.exists():
        pytest.skip(f"cb19_templates.h5 not installed: {grid_path}")
    with h5py.File(grid_path, "r") as f:
        support = grid_support("neb", "cb19")
        for pname, dataset in _OPTIONAL_AXES:
            assert dataset in f, f"{grid_path} has no {dataset}"
            axis = f[dataset][:]
            assert pname in support
            assert support[pname][0] == pytest.approx(float(axis.min()))
            assert support[pname][1] == pytest.approx(float(axis.max()))


@pytest.mark.parametrize(
    "pname,value",
    [
        pytest.param("neb_log_nH", 5.5, id="log_nH-5.5"),
        pytest.param("neb_co", 1.0, id="co-1.0"),
        pytest.param("neb_dno", 0.6, id="dno-0.6"),
    ],
)
def test_fixed_value_outside_the_axis_is_refused(ssp, tmp_path, monkeypatch, pname, value):
    """An explicit Fixed value past an axis edge is refused at build, not clipped."""
    with pytest.raises(ParameterError, match=pname):
        _cb19_model(ssp, tmp_path, monkeypatch, **{_GRAMMAR_KEY[pname]: Fixed(value)})


def test_in_grid_values_build_silently(ssp, tmp_path, monkeypatch):
    """Fixed values at the declared defaults (all inside the axes) build without error."""
    model = _cb19_model(
        ssp,
        tmp_path,
        monkeypatch,
        log_nH=Fixed(2.0),
        co=Fixed(-0.36),
        dno=Fixed(0.0),
    )
    assert model is not None
