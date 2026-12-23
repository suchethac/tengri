# SPDX-License-Identifier: BSD-3-Clause
"""The Gaussian line renderer evaluates each line only on a window of cells.

``render_nebular_lines`` evaluates a line on :data:`LINE_WINDOW_NODES` cells around its center,
and on the whole grid when its 9-sigma span is wider. The windowed render must reproduce the
whole-grid reference to round-off (values and gradients), on realistic and coarse grids.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular._shared import (
    _cell_edges,
    _nu_quadrature_weights,
    _render_dense,
    render_nebular_lines,
)
from tengri.utils.physics_constants import C_KM_S

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def _mist_like_grid() -> np.ndarray:
    """Dense optical block inside a coarse UV/IR envelope, as the SSP grids are."""
    return np.concatenate(
        [
            np.linspace(1000.0, 3500.0, 3000),
            np.linspace(3500.0, 9000.0, 5000),
            np.geomspace(9000.0, 1.0e6, 2992),
        ]
    )


def _coarse_grid() -> np.ndarray:
    return np.geomspace(900.0, 1.0e6, 500)


def _random_lines(seed: int, n: int = 138) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    wav = np.sort(rng.uniform(912.0, 25000.0, n))
    lum = rng.uniform(1e-3, 1e3, n)
    return wav, lum


def _dense(wav, lum, grid, sigma):
    """The reference: every line on every cell of the grid."""
    width = jnp.broadcast_to(jnp.asarray(sigma), wav.shape) / C_KM_S
    return _render_dense(
        wav,
        lum,
        width,
        _cell_edges(grid),
        _nu_quadrature_weights(grid),
        grid,
    )


def _windowed(wav, lum, grid, sigma):
    return render_nebular_lines(wav, lum, grid, sigma)


def _midpoint_lines(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lines centered between two nodes, where a sub-pixel profile vanishes on the grid."""
    wav = 0.5 * (grid[100:200] + grid[101:201])
    return wav, np.ones_like(wav)


@pytest.mark.parametrize("sigma", [0.0, 1.0, 50.0, 100.0, 300.0, 800.0, 2000.0])
@pytest.mark.parametrize("grid_name", ["mist_like", "coarse"])
def test_windowed_render_matches_dense_reference(grid_name, sigma):
    """Values agree with the dense reference to round-off across the declared widths."""
    grid = _mist_like_grid() if grid_name == "mist_like" else _coarse_grid()
    wav, lum = _random_lines(seed=3)
    args = (jnp.asarray(wav), jnp.asarray(lum), jnp.asarray(grid), sigma)
    sparse = np.asarray(_windowed(*args))
    dense = np.asarray(_dense(*args))
    scale = np.max(np.abs(dense))
    # #3694: the deposit weights (f nu_j - M) / (nu_j - nu_i) amplify last-bit differences between
    # the two compiled programs by nu/dnu ~ 1e3, so the windowed and dense renders agree to
    # 1.54e-12 relative at the worst bright node on the mist-like grid (sigma 50 to 2000 km/s), not
    # 1e-12. The physical accuracy of the deposit is set by the analytic-moment test in
    # tests/regression/bug/test_bug_3694_line_subcell_placement.py.
    rtol = 1e-11 if grid_name == "mist_like" and sigma > 0.0 and sigma != 1.0 else 1e-12
    np.testing.assert_allclose(sparse, dense, rtol=rtol, atol=1e-14 * scale)


def test_windowed_render_matches_dense_for_lines_centered_between_nodes():
    """A sub-pixel line centered between two nodes is reproduced exactly."""
    grid = _coarse_grid()
    wav, lum = _midpoint_lines(grid)
    args = (jnp.asarray(wav), jnp.asarray(lum), jnp.asarray(grid), 0.0)
    sparse = np.asarray(_windowed(*args))
    dense = np.asarray(_dense(*args))
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14 * np.max(np.abs(dense)))


@pytest.mark.gradient
@pytest.mark.parametrize("grid_name", ["mist_like", "coarse"])
def test_windowed_render_gradients_match_dense(grid_name):
    """d/dL and d/dsigma_v through the window agree with the dense reference."""
    grid = jnp.asarray(_mist_like_grid() if grid_name == "mist_like" else _coarse_grid())
    wav, lum = _random_lines(seed=5)
    wav, lum = jnp.asarray(wav), jnp.asarray(lum)

    def total(render):
        return lambda L, s: jnp.sum(
            render(wav, L, grid, s) * jnp.linspace(0.5, 1.5, grid.shape[0])
        )

    g_sparse = jax.grad(total(_windowed), argnums=(0, 1))(lum, 120.0)
    g_dense = jax.grad(total(_dense), argnums=(0, 1))(lum, 120.0)
    for a, b in zip(g_sparse, g_dense):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-9, atol=1e-14)


@pytest.mark.gradient
def test_windowed_render_forward_mode_matches_dense():
    """Forward-mode through the cond/checkpoint wrapper (Hessian paths) matches dense."""
    grid = jnp.asarray(_mist_like_grid())
    wav, lum = (jnp.asarray(x) for x in _random_lines(seed=9))

    def jac(render):
        return jax.jacfwd(lambda s: render(wav, lum, grid, s))(120.0)

    np.testing.assert_allclose(
        np.asarray(jac(_windowed)),
        np.asarray(jac(_dense)),
        rtol=1e-9,
        atol=1e-14,
    )
