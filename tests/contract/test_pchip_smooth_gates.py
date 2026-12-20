# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for the smooth PCHIP gates (#4154).

The Fritsch & Carlson (1980) limiter switches the endpoint slope at a local
extremum and the interior slope where the two secants change sign. Hard switches
made the gradient of an interpolated read jump when the data crossed one. The
gates are now smoothsteps; these tests pin the node-exact and monotone
properties they must keep, and that the derivative is continuous across each
former switch.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tengri.utils.grid_interp import _pchip_slopes, pchip_interp_1d

pytestmark = pytest.mark.contract


@pytest.mark.limit
def test_nodes_are_exact():
    """The interpolant reproduces every node value, monotone or not."""
    rng = np.random.default_rng(4154)
    datasets = [
        rng.uniform(-2.0, 3.0, size=7),  # non-monotone
        rng.uniform(1.0, 1.0 + 1e-10, size=6),  # near-flat
        np.zeros(5),
    ]
    x = np.array([0.0, 0.3, 1.0, 1.7, 2.5, 4.0, 6.0])
    for i, y in enumerate(datasets):
        xi = x if len(y) == len(x) else x[: len(y)]
        got = np.asarray(
            pchip_interp_1d(
                jnp.asarray(xi),
                jnp.asarray(y),
                jnp.asarray(xi),
            )
        )
        assert_allclose(got, y, rtol=1e-13, atol=1e-14, err_msg=f"dataset {i}")


@pytest.mark.limit
def test_monotone_on_monotone_data():
    """No first-difference sign reversal on monotone data, even on uneven grids."""
    rng = np.random.default_rng(2025)
    n = 9
    x_uneven = np.cumsum(rng.uniform(0.05, 5.0, size=n))
    x_uneven = np.concatenate(([0.0], x_uneven[:-1]))
    x = np.linspace(0.0, 3.0, n)
    xq = np.linspace(0.0, 3.0, 2000)

    increments = rng.uniform(0.1, 2.0, size=n)
    increments[4] = 1e-9  # nearly flat stretch
    y_up = np.cumsum(increments)

    for xi in (x, x_uneven):
        xq_i = np.linspace(xi[0], xi[-1], 2000)
        for y, sign in ((y_up, 1.0), (-y_up, -1.0)):
            got = np.asarray(pchip_interp_1d(jnp.asarray(xi), jnp.asarray(y), jnp.asarray(xq_i)))
            d = np.diff(got)
            scale = 1e-12 * (np.max(y) - np.min(y))
            if sign > 0:
                assert np.min(d) >= -scale
            else:
                assert np.max(d) <= scale


def _edge_zero_data(t):
    """First-endpoint slope ``d = -t/2`` crosses zero at ``t0 = 0``."""
    x = jnp.array([0.0, 1.0, 2.0, 3.0])
    y = jnp.array([0.0, 1.0, 4.0 + t, 8.0 + t])
    return x, y, 0.37


def _interior_sign_data(t):
    """Secant between nodes 1 and 2 is ``t``, so the interior sign flips at 0."""
    x = jnp.array([0.0, 1.0, 2.0, 3.0])
    y = jnp.array([0.0, 1.0, 1.0 + t, 2.0 + t])
    return x, y, 0.5


def _edge_cap_data(t):
    """First-endpoint slope ``d = (3 + t)/2`` reaches ``3*|m0|`` at ``t0 = 3``."""
    x = jnp.array([0.0, 1.0, 2.0, 3.0])
    y = jnp.array([0.0, 1.0, 1.0 - t, 2.0 - t])
    return x, y, 0.5


@pytest.mark.gradient
@pytest.mark.parametrize(
    ("make_data", "t0"),
    [
        (_edge_zero_data, 0.0),
        (_interior_sign_data, 0.0),
        (_edge_cap_data, 3.0),
    ],
    ids=["edge_zero", "interior_sign", "edge_cap"],
)
def test_c1_across_former_switch(make_data, t0):
    """``d/dt`` of a fixed interior read is continuous where old switches flipped."""

    def g(t):
        x, _, xq = make_data(t)
        return jax.grad(lambda tt: pchip_interp_1d(x, make_data(tt)[1], xq))(t)

    def jump(h):
        return abs(float(g(t0 + h)) - float(g(t0 - h)))

    jump_near = jump(1e-7)
    jump_far = jump(1e-3)
    assert jump_far > 1e-8, f"no signal to test (jump at h=1e-3 is {jump_far})"
    assert jump_near <= 1e-2 * jump_far


@pytest.mark.limit
def test_float32_slopes_are_finite():
    """Float32 inputs, including a flat column, give finite slopes."""
    x = jnp.asarray([0.0, 1.0, 2.5, 4.0, 7.0], dtype=jnp.float32)
    y = jnp.asarray(
        [
            [0.0, 1.0, 2.0],
            [2.0, 1.0, 2.0],
            [-1.0, 1.0, 2.0],
            [3.5, 1.0, 2.0],
            [0.5, 1.0, 2.0],
        ],
        dtype=jnp.float32,
    )
    slopes = _pchip_slopes(x, y)
    assert slopes.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(slopes)))
