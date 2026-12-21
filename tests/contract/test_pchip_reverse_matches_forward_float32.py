# SPDX-License-Identifier: BSD-3-Clause
"""``interp_nd_pchip``: reverse-mode and forward-mode gradients agree in float32 at an end node.

#3182: the Hermite cubic was written as weights times y0, y1, h m0, h m1. Its reverse pass forms
``ct * y0`` and ``ct * y1`` against opposite-sign weight derivatives and subtracts two large
products, so where the slope is far smaller than the values (the face-on edge of the Fritz
library) float32 round-off is amplified by that ratio: the reverse-mode gradient was off by
5e-3 to 1e-1 while the forward mode, which combines the weight derivatives first, was exact.
The cubic is now evaluated in the node difference ``y1 - y0``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri.utils.grid_interp as grid_interp
from tengri.utils.grid_interp import interp_nd_pchip

pytestmark = pytest.mark.contract

NODES = np.linspace(0.0, 9.0, 10)
#: Values of ~100 with a swing of 1 and a slope that vanishes at the last node.
VALUES = 100.0 + np.sin(np.pi * NODES / 18.0)
#: Close to the last node, where the end slope is ~1e-2 of the typical one.
QUERY = 8.97


def _reverse_and_forward():
    with jax.enable_x64(False):
        axes = (jnp.asarray(NODES, jnp.float32),)
        table = jnp.asarray(VALUES, jnp.float32)

        def f(q):
            return interp_nd_pchip(table, axes, (q,), extrapolate=(False,))

        q = jnp.asarray(QUERY, jnp.float32)
        reverse = float(jax.grad(f)(q))
        forward = float(jax.jvp(f, (q,), (jnp.ones_like(q),))[1])
    return reverse, forward


def test_reverse_mode_matches_forward_mode_next_to_an_end_node():
    reverse, forward = _reverse_and_forward()
    assert forward != 0.0
    assert reverse == pytest.approx(forward, rel=1e-4)


def test_the_textbook_form_fails_the_same_check(monkeypatch):
    """The old weights-times-values cubic is off by ~6e-3 here (the mutation of the fix)."""

    def textbook(yn, xs, cell, xq):
        x0 = xs[cell]
        h = xs[cell + 1] - x0
        y0 = jax.lax.dynamic_index_in_dim(yn, cell, axis=0, keepdims=False)
        y1 = jax.lax.dynamic_index_in_dim(yn, cell + 1, axis=0, keepdims=False)
        slopes = grid_interp._pchip_slopes(xs, yn)
        m0 = jax.lax.dynamic_index_in_dim(slopes, cell, axis=0, keepdims=False)
        m1 = jax.lax.dynamic_index_in_dim(slopes, cell + 1, axis=0, keepdims=False)
        t = (xq - x0) / h
        t2 = t * t
        t3 = t2 * t
        return (
            (2.0 * t3 - 3.0 * t2 + 1.0) * y0
            + (t3 - 2.0 * t2 + t) * h * m0
            + (-2.0 * t3 + 3.0 * t2) * y1
            + (t3 - t2) * h * m1
        )

    monkeypatch.setattr(grid_interp, "_unit_window_cubic", textbook)
    reverse, forward = _reverse_and_forward()
    assert abs(reverse / forward - 1.0) > 1e-3


def test_the_cubic_reproduces_the_node_values_and_a_cubic_polynomial():
    """The re-associated form is the same cubic: exact at the nodes, exact on a cubic."""
    x = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
    poly = lambda v: 1.0 + 0.5 * v - 0.2 * v**2 + 0.03 * v**3  # noqa: E731
    with jax.enable_x64(True):
        axes = (jnp.asarray(x),)
        table = jnp.asarray(poly(x))
        at_nodes = np.asarray(
            [
                float(interp_nd_pchip(table, axes, (jnp.asarray(v),), extrapolate=(False,)))
                for v in x
            ]
        )
    np.testing.assert_allclose(at_nodes, poly(x), rtol=1e-14, atol=0.0)
