# SPDX-License-Identifier: BSD-3-Clause
"""``interp_nd_pchip_points`` equals a loop of ``interp_nd_pchip``; one read is traced (#3884)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri  # noqa: F401  (import tengri before jax)
from tengri.utils import grid_interp as gi
from tengri.utils.grid_interp import interp_nd_pchip, interp_nd_pchip_points


def _table(seed: int = 0):
    rng = np.random.default_rng(seed)
    dims = (3, 4, 3, 5, 2, 6)
    axes = tuple(
        jnp.asarray(np.sort(rng.uniform(0.0, 1.0, n)) + np.arange(n) * 1e-3) for n in dims
    )
    grid = jnp.asarray(rng.normal(size=(*dims, 7)))
    points = jnp.asarray(
        [
            [0.2, 0.5, 0.3, 0.6, 0.4, 0.7],
            [0.9, 0.1, 0.8, 0.2, 0.5, 0.1],
            [0.55, 0.45, 0.61, 0.33, 0.52, 0.88],
            [1.4, 0.5, 0.3, 0.6, 0.4, 0.7],  # outside the hull on the first axis
        ]
    )
    return grid, axes, points


@pytest.mark.contract
def test_points_equal_loop_of_single_reads():
    grid, axes, points = _table()
    batched = interp_nd_pchip_points(grid, axes, points)
    looped = jnp.stack([interp_nd_pchip(grid, axes, tuple(p)) for p in points])
    assert batched.shape == (points.shape[0], 7)
    np.testing.assert_allclose(np.asarray(batched), np.asarray(looped), rtol=1e-12, atol=0.0)


@pytest.mark.contract
def test_points_gradient_equals_sum_of_single_gradients():
    grid, axes, points = _table()

    def total_batched(pts):
        return interp_nd_pchip_points(grid, axes, pts).sum()

    def total_looped(pts):
        return sum(interp_nd_pchip(grid, axes, tuple(p)).sum() for p in pts)

    np.testing.assert_allclose(
        np.asarray(jax.grad(total_batched)(points)),
        np.asarray(jax.grad(total_looped)(points)),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.regression_bug
def test_stencil_read_traced_once_for_many_points(monkeypatch):
    grid, axes, points = _table()
    calls = []
    original = gi._evaluate_stencils

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(gi, "_evaluate_stencils", counting)
    jax.jit(lambda pts: interp_nd_pchip_points(grid, axes, pts)).lower(points)
    assert len(calls) == 1, f"stencil read traced {len(calls)} times for {points.shape[0]} points"
