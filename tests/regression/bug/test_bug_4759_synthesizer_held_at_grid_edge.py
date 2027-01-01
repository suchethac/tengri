# SPDX-License-Identifier: BSD-3-Clause
"""The Synthesizer AGN lookups hold every axis at the grid edge (#4759).

The ``/spectra/nebular`` table is linear in flux. Carrying the slope of a falling spectrum
past the last node made ``L_nu`` negative: with two nodes a decade or more apart, half a
spacing was enough. The spectrum here changes by a factor of 100 along one axis at a time;
the line and ionizing-rate tables vary by a few tenths of a dex along every axis.
"""

from __future__ import annotations

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.agn.blocks.nlr import nlr_synthesizer_spectra_block
from tengri.components.nebular import agn_nebular as an
from tests._synthesizer_grid import AXES, AXIS_EXTENT_LOG10, write_synthesizer_agn_grids

pytestmark = pytest.mark.regression_bug

_BACKENDS = {"nlr": an.SynthesizerNLRBackend, "blr": an.SynthesizerBLRBackend}
_ARGUMENT = {
    "mass": "log_bh_mass",
    "accretion_rate_eddington": "log_eddington",
    "cosine_inclination": "cosine_inclination",
    "metallicities": "log_metallicity",
    "ionisation_parameter": "log_ionU",
    "hydrogen_density": "log_nH",
}
_NODES = {
    "mass": "mass",
    "accretion_rate_eddington": "edd",
    "cosine_inclination": "cos",
    "metallicities": "met",
    "ionisation_parameter": "ionU",
    "hydrogen_density": "nH",
}
_EXTENT = {**AXIS_EXTENT_LOG10, "cosine_inclination": AXES["cosine_inclination"]}
_CENTER = {_ARGUMENT[axis]: float(np.mean(ends)) for axis, ends in _EXTENT.items()}
_WAVE = np.geomspace(1000.0, 9000.0, 40)


def _spectrum(backend, point):
    wave = jnp.asarray(_WAVE)
    # A faint source, so that the values and their sums stay of order one.
    point = {k: v for k, v in point.items() if k != "cosine_inclination"}
    return backend.predict_agn_nebular_spectrum(wave, 20.0, **point) * 1e10


def _lines(backend, point):
    lines = backend.predict_agn_nlr_lines(**point, log_qh=0.0)[1]
    return jnp.where(jnp.isfinite(lines), lines, 0.0)


def _ionizing_rate(backend, point):
    return backend.interp_log_qh_specific(**point)


_REGIONS = pytest.mark.parametrize("region", ["nlr", "blr"])
# The spectrum is read at a fixed inclination, so that axis has no query to move.
_LOOKUP_AXIS = pytest.mark.parametrize(
    ("lookup", "axis"),
    [
        (lookup, axis)
        for lookup in (_spectrum, _lines, _ionizing_rate)
        for axis in sorted(_ARGUMENT)
        if not (lookup is _spectrum and axis == "cosine_inclination")
    ],
)
_SIDE = pytest.mark.parametrize("side", [0, 1], ids=["below", "above"])
_PRECISION = pytest.mark.parametrize("x64", [True, False], ids=["float64", "float32"])


def _backend(directory, region, axis, side):
    """A grid whose spectrum falls by 100 along ``axis`` toward ``side``."""
    path = write_synthesizer_agn_grids(directory) / f"test_grid_agn-{region}.hdf5"
    index = np.indices((2,) * 6)[list(AXES).index(axis)]
    factor = np.where(index == side, 0.01, 1.0)[..., None]
    with h5py.File(path, "r+") as f:
        f["spectra/nebular"][...] = factor * 1e-15
    return _BACKENDS[region](path)


@_PRECISION
@_LOOKUP_AXIS
@_SIDE
@_REGIONS
def test_outside_the_grid_the_edge_value_is_held(tmp_path, region, axis, side, lookup, x64):
    with jax.enable_x64(x64):
        backend = _backend(tmp_path, region, axis, side)
        name, ends = _ARGUMENT[axis], _EXTENT[axis]
        edge, outward = ends[side], (ends[1] - ends[0]) * (1 if side else -1)

        def at(x):
            return lookup(backend, {**_CENTER, name: x})

        expected = np.asarray(at(jnp.asarray(edge, dtype=float)))
        assert expected.dtype == (np.float64 if x64 else np.float32)
        assert np.all(np.isfinite(expected)) and np.any(expected != 0.0)
        # Past the edge by round-off, by half a spacing and by two spacings.
        for step in (1e-6, 0.5, 2.0):
            x = jnp.asarray(edge + step * outward, dtype=float)
            held = np.asarray(at(x))
            np.testing.assert_allclose(held, expected, rtol=1e-12 if x64 else 2e-5, atol=0.0)
            if lookup is _spectrum:
                assert held.min() > 0.0
            assert float(jax.grad(lambda v: jnp.sum(at(v)))(x)) == 0.0


@_PRECISION
@_LOOKUP_AXIS
@_SIDE
@_REGIONS
def test_up_to_the_edge_the_lookup_responds(tmp_path, region, axis, side, lookup, x64):
    """The slope on the last node is the one inside the grid, not half of it."""
    with jax.enable_x64(x64):
        backend = _backend(tmp_path, region, axis, side)
        name, ends = _ARGUMENT[axis], _EXTENT[axis]

        def slope(x):
            x = jnp.asarray(x, dtype=float)
            return float(jax.grad(lambda v: jnp.sum(lookup(backend, {**_CENTER, name: v})))(x))

        inside = slope(ends[side] + 0.01 * (ends[1 - side] - ends[side]))
        assert np.isfinite(inside) and inside != 0.0
        node = np.asarray(getattr(backend, f"_{_NODES[axis]}_sorted"))[-side]
        assert slope(node) == pytest.approx(inside, rel=1e-3)


def test_narrow_line_density_below_the_grid_gives_the_edge_result(tmp_path, monkeypatch):
    """``agn_nlr_logn`` runs from 2 to 4 and the test grid starts at 4."""
    write_synthesizer_agn_grids(tmp_path)
    monkeypatch.setenv("TENGRI_SYNTHESIZER_AGN_GRID_DIR", str(tmp_path))
    wave = jnp.asarray(_WAVE)

    def emission(logn):
        kwargs = dict(agn_log_mbh=8.5, agn_log_ledd=-0.5, agn_nlr_logU=-1.5, agn_nlr_logZ=-2.5)
        return nlr_synthesizer_spectra_block(wave, 12.0, None, agn_nlr_logn=logn, **kwargs)[1]

    edge = np.asarray(emission(4.0))
    assert edge.max() > 0.0
    for logn in (2.0, 3.0):
        np.testing.assert_allclose(np.asarray(emission(logn)), edge, rtol=1e-12)
