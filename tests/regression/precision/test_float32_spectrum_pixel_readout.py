# SPDX-License-Identifier: BSD-3-Clause
"""The flux-conserving pixel readout keeps its redshift gradient in float32 (#3182).

``_lattice_edge_readout`` reads the cumulative integral of the spectrum at the pixel edges
with a cubic. Written as Hermite weights times the cumulative integral, its derivative is a
small difference of large terms, which float32 rounds away. The cubic is now written from
the cell's lower node.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.spectrum import (
    _LATTICE_DLNLAMBDA,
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
