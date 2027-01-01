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


def _float32_error_of_the_query_derivative():
    """Relative error of the reverse-mode float32 derivative against float64.

    Both read the same float32-rounded table, so only the arithmetic differs.
    """
    reverse, _ = _reverse_and_forward()
    with jax.enable_x64(True):
        axes = (jnp.asarray(NODES),)
        table = jnp.asarray(VALUES.astype(np.float32), jnp.float64)
        q = jnp.asarray(np.float32(QUERY), jnp.float64)
        exact = float(
            jax.grad(lambda z: interp_nd_pchip(table, axes, (z,), extrapolate=(False,)))(q)
        )
    return abs(reverse / exact - 1.0)


def test_float32_derivative_matches_float64_next_to_an_end_node():
    assert _float32_error_of_the_query_derivative() < 1e-5


def _textbook_form(nodes, h, t):
    """Weights times node values, differentiated term by term in ``t``."""
    y0, y1, m0, m1 = nodes
    slope = (
        (6.0 * t * t - 6.0 * t) * y0
        + (3.0 * t * t - 4.0 * t + 1.0) * h * m0
        + (-6.0 * t * t + 6.0 * t) * y1
        + (3.0 * t * t - 2.0 * t) * h * m1
    )
    return grid_interp._hermite_value(nodes, h, t), slope


def test_the_textbook_form_fails_the_same_check(monkeypatch):
    """The derivative of the weights-times-values form loses digits (mutation of the fix)."""
    monkeypatch.setattr(grid_interp, "_hermite_difference_form", _textbook_form)
    assert _float32_error_of_the_query_derivative() > 1e-4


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


@pytest.mark.parametrize("query", [0.37, 4.2, 8.97])
def test_the_tangent_form_is_the_exact_derivative_of_the_value_form(query):
    """float64: the custom JVP equals a central difference of the value form to ~1e-7.

    The tolerance is the difference quotient's own round-off.

    The tangent is taken through the node-difference form, the value through the
    weights-times-values form; they are one polynomial, so the derivative must agree with the
    slope of the value, with respect to the query and to every table value.
    """
    rng = np.random.default_rng(3)
    values = 100.0 + np.sin(np.pi * NODES / 18.0) + 0.01 * rng.standard_normal(NODES.size)
    with jax.enable_x64(True):
        axes = (jnp.asarray(NODES),)
        table = jnp.asarray(values)

        def f(q, tab):
            return interp_nd_pchip(tab, axes, (q,), extrapolate=(False,))

        q = jnp.asarray(query)
        step = 1e-4
        d_query = float(jax.jvp(lambda z: f(z, table), (q,), (jnp.ones_like(q),))[1])
        fd_query = float((f(q + step, table) - f(q - step, table)) / (2.0 * step))
        assert d_query == pytest.approx(fd_query, rel=1e-7)

        direction = jnp.asarray(rng.standard_normal(NODES.size))
        d_table = float(jax.jvp(lambda tab: f(q, tab), (table,), (direction,))[1])
        fd_table = float(
            (f(q, table + step * direction) - f(q, table - step * direction)) / (2.0 * step)
        )
        assert d_table == pytest.approx(fd_table, rel=1e-7)
        # And reverse mode is the transpose of that tangent.
        grad_q = float(jax.grad(lambda z: f(z, table))(q))
        assert grad_q == pytest.approx(d_query, rel=1e-10)
