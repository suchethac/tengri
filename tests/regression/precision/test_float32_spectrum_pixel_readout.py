# SPDX-License-Identifier: BSD-3-Clause
"""The flux-conserving pixel readout keeps its redshift gradient in float32 (#3182).

``_lattice_edge_readout`` reads the cumulative integral of the spectrum at the pixel edges
with a cubic. Written as Hermite weights times the cumulative integral, its derivative is a
small difference of large terms, which float32 rounds away. The cubic is now written from
the cell's lower node.

A pixel integral is the difference of two running totals, and a wavelength's place in its cell
is the difference of two logarithms; both lose digits in float32 on a spectrum with lines
(#4326). The tests below hold the loaded and read-back spectrum to float64.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.spectrum import (
    _LATTICE_DLNLAMBDA,
    _lattice_cell_means,
    _lattice_center_readout,
    _lattice_edge_readout,
    _lattice_position,
)

pytestmark = pytest.mark.regression_bug

_N_CELLS = 9000
_ORIGIN = float(np.log(4000.0))


def _weights_times_cumulative(g, origin, n_cells, edges):
    """The textbook Hermite form the readout used before."""
    h = _LATTICE_DLNLAMBDA
    x = _lattice_position(edges, origin)
    cum = jnp.concatenate([jnp.zeros((1,), dtype=g.dtype), jnp.cumsum(g * h)])
    slope = jnp.concatenate([g[:1], 0.5 * (g[1:] + g[:-1]), g[-1:]])
    kb = jnp.clip(jnp.floor(x).astype(jnp.int32), 0, n_cells - 1)
    t = x - kb
    t2, t3 = t**2, t**3
    cum_edge = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * cum[kb]
        + (t3 - 2.0 * t2 + t) * h * slope[kb]
        + (3.0 * t2 - 2.0 * t3) * cum[kb + 1]
        + (t3 - t2) * h * slope[kb + 1]
    )
    return (cum_edge[1:] - cum_edge[:-1]) / (edges[1:] - edges[:-1])


def _values_and_vjps(readout, dtype):
    """Pixel values and shift gradients, for 6 shifts of the edges and 20 cotangents."""
    lam = np.exp(_ORIGIN + (np.arange(_N_CELLS) + 0.5) * _LATTICE_DLNLAMBDA)
    lines = [
        3.0 * np.exp(-0.5 * ((lam / center - 1.0) / 3e-4) ** 2)
        for center in np.linspace(lam[100], lam[-100], 9)
    ]
    g = jnp.asarray(1.0 + 0.3 * np.sin(lam / 300.0) + sum(lines), dtype)
    edges = jnp.asarray(np.linspace(lam[50], lam[-50], 501), dtype)
    rng = np.random.default_rng(0)
    cotangents = jnp.asarray(rng.normal(size=(20, 500)), dtype)
    shifts = jnp.asarray(rng.uniform(-1e-3, 1e-3, 6), dtype)

    def one(z):
        value, vjp = jax.vjp(
            lambda q: readout(g, jnp.asarray(_ORIGIN, dtype), _N_CELLS, edges * (1.0 + q)), z
        )
        return value, jax.vmap(lambda c: vjp(c)[0])(cotangents)

    values, grads = jax.vmap(one)(shifts)
    assert values.dtype == grads.dtype == dtype
    return np.asarray(values, float), np.asarray(grads, float)


def test_the_float64_readout_equals_the_textbook_hermite_form():
    value, grad = _values_and_vjps(_lattice_edge_readout, jnp.float64)
    value_ref, grad_ref = _values_and_vjps(_weights_times_cumulative, jnp.float64)
    np.testing.assert_allclose(value, value_ref, rtol=1e-12)
    # The textbook form's own round-off sets the gradient's floor; scale by its typical size.
    np.testing.assert_allclose(grad, grad_ref, rtol=0, atol=1e-10 * np.median(np.abs(grad_ref)))


def test_the_float32_shift_gradient_matches_float64():
    _, grad32 = _values_and_vjps(_lattice_edge_readout, jnp.float32)
    _, grad64 = _values_and_vjps(_lattice_edge_readout, jnp.float64)
    # Measured median 9e-4; the textbook form gives 4e-3.
    assert np.median(np.abs(grad32 / grad64 - 1.0)) < 2e-3


def _load_and_read(readout, lam, dtype):
    """Load a spectrum with nine lines onto the lattice and read it back at ``lam``."""
    wave = np.linspace(4000.0, 7000.0, 3001)
    sed = (
        1.0
        + 0.3 * np.sin(wave / 300.0)
        + sum(
            30.0 * np.exp(-0.5 * ((wave - center) / 1.5) ** 2)
            for center in np.linspace(4200.0, 6800.0, 9)
        )
    )

    @jax.jit
    def run(wave, sed, lam, origin):
        means = _lattice_cell_means(wave, sed, origin, _N_CELLS, None)
        return readout(means, origin, _N_CELLS, lam)

    # Both precisions get the same float32-representable inputs: only the arithmetic differs.
    # The lattice nodes take the process precision, so float32 needs x64 off.
    with jax.enable_x64(dtype == jnp.float64):
        inputs = (wave, sed, lam, np.log(4100.0))
        out = run(*(jnp.asarray(np.float32(a), dtype) for a in inputs))
    assert out.dtype == dtype
    return np.asarray(out, float)


@pytest.mark.parametrize(
    "readout, lam",
    [
        (_lattice_edge_readout, np.linspace(4150.0, 6350.0, 1001)),
        (_lattice_center_readout, np.linspace(4150.0, 6350.0, 1000)),
    ],
    ids=["pixel_mean", "point"],
)
def test_a_float32_spectrum_with_lines_reads_back_as_float64(readout, lam):
    got = _load_and_read(readout, lam, jnp.float32)
    want = _load_and_read(readout, lam, jnp.float64)
    err = np.abs(got / want - 1.0)
    on_line = want > 2.0 * np.median(want)
    assert on_line.sum() > 20
    # Measured 9e-8 overall and 6e-5 on the lines; before #4326, 1.1e-4 for the pixel means
    # overall and 1.1e-4 on the lines for both readouts.
    assert np.median(err) < 1e-6
    assert np.median(err[on_line]) < 8e-5


@pytest.mark.parametrize("width", [0.1, 0.01])
def test_a_narrow_pixel_reads_back_as_float64(width):
    edges = 5500.0 + width * np.arange(-500, 501)
    got = _load_and_read(_lattice_edge_readout, edges, jnp.float32)
    want = _load_and_read(_lattice_edge_readout, edges, jnp.float64)
    # Measured at most 4e-4 and 6e-4; before #4326, 7e-3 and 7e-2.
    np.testing.assert_allclose(got, want, rtol=1e-3)


def test_pixels_may_decrease_where_cameras_overlap():
    lam = np.exp(_ORIGIN + (np.arange(_N_CELLS) + 0.5) * _LATTICE_DLNLAMBDA)
    g = jnp.asarray(1.0 + 0.3 * np.sin(lam / 300.0))
    edges = jnp.asarray(
        np.concatenate([np.linspace(4200.0, 5600.0, 701), np.linspace(5400.0, 6200.0, 401)])
    )
    np.testing.assert_allclose(
        _lattice_edge_readout(g, _ORIGIN, _N_CELLS, edges),
        _weights_times_cumulative(g, _ORIGIN, _N_CELLS, edges),
        rtol=1e-10,
    )
