# SPDX-License-Identifier: BSD-3-Clause
"""The Synthesizer NLR/BLR blocks read their grid with node-exact PCHIP.

A small grid with the layout of Synthesizer's ``test_grid_agn-<region>.hdf5`` is written to
a temporary folder, so these cells run where the real grids are absent. Every stored array is
a product of one factor per axis; the ratio of two block spectra is then the ratio of the
interpolated mass or Eddington factors, which SciPy's PCHIP gives independently from the
written values (``/spectra`` is interpolated in the value, ``/lines`` in its log10).
"""

from __future__ import annotations

import dataclasses
import shutil

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from tengri.components.agn.blocks.blr import (
    blr_synthesizer_block,
    blr_synthesizer_spectra_block,
)
from tengri.components.agn.blocks.nlr import (
    nlr_synthesizer_block,
    nlr_synthesizer_spectra_block,
)
from tengri.components.grid_support import _synthesizer_agn_support
from tengri.components.nebular.agn_nebular import _load_synthesizer_nlr_grid
from tests._synthesizer_grid import write_synthesizer_agn_grids

pytestmark = pytest.mark.contract

_BLOCKS = {
    ("spectra", "nlr"): nlr_synthesizer_spectra_block,
    ("spectra", "blr"): blr_synthesizer_spectra_block,
    ("lines", "nlr"): nlr_synthesizer_block,
    ("lines", "blr"): blr_synthesizer_block,
}
_M_SUN_KG = 1.98841586e30  # the grid stores the black-hole mass axis in kg
_WAVE = np.linspace(4000.0, 7500.0, 1401)  # [Angstrom]

#: Nodes of log10(M_BH / Msun) and log10(L / L_Edd).
_NODES = {"mbh": np.array([7.0, 8.0, 9.0]), "ledd": np.array([-2.0, -1.0, 0.0])}
_BASE = {"mbh": 8.0, "ledd": -1.0}
#: Factor of each node [dex], curved so that averaging over neighbors changes the middle value.
_DEX = {
    "nlr": {"mbh": np.array([0.0, 0.5, 0.6]), "ledd": np.array([0.0, 0.1, 0.7])},
    "blr": {"mbh": np.array([0.0, -0.1, -0.8]), "ledd": np.array([0.0, 0.6, 0.8])},
}
#: The same for log10(Q_H / L_bol), which the ``/lines`` read divides out and multiplies back.
_DEX_QH = {"mbh": np.array([0.0, -0.1, -0.5]), "ledd": np.array([0.0, 0.3, 0.4])}
_LINES_AIR = {b"H  1 4861.32A": 4861.32, b"O  3 5006.84A": 5006.84, b"H  1 6562.80A": 6562.80}


def _write_grid(path, region):
    """Write the grid; the axis order is mass, Eddington, cos(i), Z, U, n_H."""
    others = [np.array([0.0, 0.2]), np.array([0.0, 0.3]), np.array([0.0, 0.1]), np.array([0, 0.4])]

    def table(dex):
        total = 0.0
        for i, values in enumerate([dex["mbh"], dex["ledd"], *others]):
            total = total + np.reshape(values, [-1 if j == i else 1 for j in range(6)])
        return total

    dex = table(_DEX[region])
    wave = np.linspace(3000.0, 9000.0, 61)
    with h5py.File(path, "w") as f:
        f["axes/mass"] = 10.0 ** _NODES["mbh"] * _M_SUN_KG
        f["axes/accretion_rate_eddington"] = 10.0 ** _NODES["ledd"]
        f["axes/cosine_inclination"] = np.array([0.2, 0.5])
        f["axes/metallicities"] = np.array([1e-3, 1e-2])
        f["axes/ionisation_parameter"] = np.array([1e-2, 1e-1])
        f["axes/hydrogen_density"] = np.array([1e3, 1e4])
        f["lines/id"] = np.array(list(_LINES_AIR))
        f["lines/wavelength"] = np.array(list(_LINES_AIR.values()))
        f["lines/luminosity"] = 10.0 ** dex[..., None] * np.array([1e-3, 3e-3, 2e-3])
        f["log10_specific_ionising_luminosity/HI"] = 17.0 + table(_DEX_QH)
        f["spectra/wavelength"] = wave
        f["spectra/nebular"] = 10.0 ** dex[..., None] * 1e-17 * (wave / 5000.0) ** -1.5


@pytest.fixture(scope="module")
def grid_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthesizer_agn")
    for region in _DEX:
        _write_grid(folder / f"test_grid_agn-{region}.hdf5", region)
    return folder


@pytest.fixture(autouse=True)
def _use_grid(grid_dir, monkeypatch):
    monkeypatch.setenv("TENGRI_SYNTHESIZER_AGN_GRID_DIR", str(grid_dir))


def _light(key, **moved):
    """Summed block light [erg/s/Angstrom] with one axis moved off the base node."""
    at = {**_BASE, **moved}
    region = key[1]
    out = _BLOCKS[key](
        _WAVE,
        12.0,
        1e41,
        **{f"agn_{region}_cf": 0.1, f"agn_{region}_logU": -2.0, f"agn_{region}_logZ": -2.0},
        agn_log_mbh=at["mbh"],
        agn_log_ledd=at["ledd"],
    )
    return jnp.sum(out[1] if isinstance(out, tuple) else out)


def _expected(key, axis, x):
    """log10 of the interpolated factor at ``x``, from the written values and SciPy."""
    nodes, dex = _NODES[axis], _DEX[key[1]][axis]
    if key[0] == "spectra":
        return np.log10(PchipInterpolator(nodes, 10.0**dex)(x))
    qh = _DEX_QH[axis]
    return PchipInterpolator(nodes, dex - qh)(x) + PchipInterpolator(nodes, qh)(x)


_cells = pytest.mark.parametrize("key", list(_BLOCKS), ids="/".join)


@_cells
@pytest.mark.parametrize("axis, node", [("mbh", 0), ("mbh", 2), ("ledd", 0), ("ledd", 2)])
def test_ratio_between_nodes_is_the_stored_ratio(key, axis, node):
    """Moving one axis from its middle node to an end node gives the ratio in the file."""
    ratio = _light(key, **{axis: _NODES[axis][node]}) / _light(key)
    dex = _DEX[key[1]][axis]
    np.testing.assert_allclose(ratio, 10.0 ** (dex[node] - dex[1]), rtol=1e-10)


@_cells
@pytest.mark.parametrize("axis, x", [("mbh", 7.5), ("mbh", 8.3), ("ledd", -1.5), ("ledd", -0.3)])
def test_ratio_off_the_nodes_is_pchip(key, axis, x):
    """Between nodes the factor is SciPy's PCHIP of the stored values."""
    ratio = _light(key, **{axis: x}) / _light(key)
    want = 10.0 ** (_expected(key, axis, x) - _expected(key, axis, _BASE[axis]))
    np.testing.assert_allclose(ratio, want, rtol=1e-10)


@_cells
@pytest.mark.parametrize("axis, x", [("mbh", 8.3), ("ledd", -0.3)])
def test_gradient_matches_the_interpolant(key, axis, x):
    """d log10(light)/d(axis) equals the slope of the reference interpolant."""
    got = jax.grad(lambda v: jnp.log10(_light(key, **{axis: v})))(x)
    h = 1e-5
    want = (_expected(key, axis, x + h) - _expected(key, axis, x - h)) / (2 * h)
    assert abs(want) > 1e-2
    np.testing.assert_allclose(got, want, rtol=1e-6)


#: Older axis name -> plural name of current Synthesizer downloads. ``metallicities`` is the same
#: in both, so it is not renamed.
_PLURAL_AXES = {
    "mass": "masses",
    "accretion_rate_eddington": "accretion_rates_eddington",
    "cosine_inclination": "cosine_inclinations",
    "ionisation_parameter": "ionisation_parameters",
    "hydrogen_density": "hydrogen_densities",
}


@pytest.mark.parametrize("region", ["nlr", "blr"])
def test_plural_axis_names_load_like_the_singular_ones(region, tmp_path, monkeypatch):
    """A grid whose axes carry the plural names loads to the same arrays and the same support."""
    singular = tmp_path / "singular"
    singular.mkdir()
    write_synthesizer_agn_grids(singular)
    plural = tmp_path / "plural"
    plural.mkdir()
    src = singular / f"test_grid_agn-{region}.hdf5"
    dst = plural / src.name
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for old, new in _PLURAL_AXES.items():
            f["axes"].move(old, new)

    old_grid = _load_synthesizer_nlr_grid(src)
    new_grid = _load_synthesizer_nlr_grid(dst)
    arrays = [
        field.name
        for field in dataclasses.fields(old_grid)
        if hasattr(getattr(old_grid, field.name), "shape")
    ]
    assert arrays
    for name in arrays:
        np.testing.assert_array_equal(
            getattr(new_grid, name), getattr(old_grid, name), err_msg=name
        )

    monkeypatch.setenv("TENGRI_SYNTHESIZER_AGN_GRID_DIR", str(singular))
    old_support = _synthesizer_agn_support(region, density=True)()
    monkeypatch.setenv("TENGRI_SYNTHESIZER_AGN_GRID_DIR", str(plural))
    new_support = _synthesizer_agn_support(region, density=True)()
    assert old_support
    assert new_support == old_support


def test_axis_missing_under_both_names_raises_keyerror(tmp_path):
    """An axis present under neither its old nor its plural name is refused, naming both."""
    write_synthesizer_agn_grids(tmp_path)
    path = tmp_path / "test_grid_agn-nlr.hdf5"
    with h5py.File(path, "r+") as f:
        del f["axes/mass"]
    with pytest.raises(KeyError, match=r"'mass'.*'masses'"):
        _load_synthesizer_nlr_grid(path)
