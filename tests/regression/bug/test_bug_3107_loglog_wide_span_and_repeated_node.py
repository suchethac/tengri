# SPDX-License-Identifier: BSD-3-Clause
"""#3107: ``loglog_integral``'s non-positive branch is finite on a wide span and a repeated node.

A segment with a zero endpoint integrates ``F = y x^-p`` linear in ``t = ln x``:

.. math:: I = \\int_0^a F(t)\\, x_0^q e^{q t}\\, dt, \\qquad q = p + 1.

Two inputs broke the first form of the branch (``E0 = expm1(q a) / q``,
``E1 = (a e^{q a} - E0) / q``, then ``x0**q * (...)``):

* a wide ``ln x`` span with a large ``q`` (here ``a = 34.5``, ``q = 21``, ``q a = 724 > 709``):
  ``exp(q a)`` overflows to ``inf`` although ``x1**q = 1e252`` is representable;
* a repeated node (``x0 == x1``, ``a = 0``), which a publication grid carries: the slope
  ``(F1 - F0) / a`` is ``0 / 0``, so every segment sum became NaN. Every
  ``native_bolometric_nu`` call of the SKIRTOR ADAF disc hit this (test_bug_2851).

The reference is a float64 Gauss-Legendre quadrature in ``t`` outside tengri, with the exponent
formed as one number so nothing overflows before the product.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.grid_interp import loglog_integral

pytestmark = pytest.mark.regression_bug

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(3000)


def _reference(x, y, p):
    """Dense quadrature of the interpolant ``F`` linear in ``ln x``, on every segment."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    q = p + 1.0
    total = 0.0
    for x0, x1, y0, y1 in zip(x[:-1], x[1:], y[:-1], y[1:], strict=True):
        a = np.log(x1 / x0)
        if a == 0.0:
            continue
        f0, f1 = y0 * x0 ** (-p), y1 * x1 ** (-p)
        t = 0.5 * a * (_NODES + 1.0)
        w = 0.5 * a * _WEIGHTS
        total += np.sum(w * (f0 + (f1 - f0) * t / a) * np.exp(q * (np.log(x0) + t)))
    return total


@pytest.mark.parametrize("descending", [False, True])
def test_wide_span_zero_endpoint_is_finite_and_matches_quadrature(descending):
    p = 20.0
    x = np.array([1.0e-3, 1.0e12])
    y = np.array([0.0, 1.0e-240])  # F = y x^-p: 0 at x0, 1 at x1
    if descending:
        x, y = x[::-1], y[::-1]
    got = float(loglog_integral(jnp.asarray(x), jnp.asarray(y), weight_power=p))
    ref = _reference(x, y, p) * (-1.0 if descending else 1.0)
    assert np.isfinite(got)
    assert got == pytest.approx(ref, rel=1e-9)


def test_wide_span_gradient_is_finite_and_nonzero():
    p = 20.0
    x = jnp.asarray([1.0e-3, 1.0e12])
    y = jnp.asarray([0.0, 1.0e-240])
    grad = np.asarray(jax.grad(lambda yy: loglog_integral(x, yy, weight_power=p))(y))
    assert np.all(np.isfinite(grad))
    assert grad[1] != 0.0 and grad[0] != 0.0
    # d I / d y1 is the same integral with F = t / a, evaluated at unit y1
    expected = _reference(np.array([1.0e-3, 1.0e12]), np.array([0.0, 1.0]), p)
    assert grad[1] == pytest.approx(expected, rel=1e-9)


def test_repeated_node_with_zero_endpoints_integrates_to_the_distinct_segments():
    x = np.array([1.0, 2.0, 2.0, 4.0, 4.0, 8.0])
    y = np.array([0.0, 3.0, 0.0, 0.0, 5.0, 0.0])
    for p in (0.0, -2.0, -1.0):
        got = float(loglog_integral(jnp.asarray(x), jnp.asarray(y), weight_power=p))
        ref = sum(
            _reference(x[i : i + 2], y[i : i + 2], p) if x[i] != x[i + 1] else 0.0
            for i in range(len(x) - 1)
        )
        assert np.isfinite(got)
        assert got == pytest.approx(ref, rel=1e-6, abs=1e-12)


def test_repeated_node_gradient_is_finite():
    x = jnp.asarray([1.0, 2.0, 2.0, 4.0])
    y = jnp.asarray([0.0, 3.0, 0.0, 5.0])
    grad = np.asarray(jax.grad(lambda yy: loglog_integral(x, yy, weight_power=-2.0))(y))
    assert np.all(np.isfinite(grad))
    assert np.any(grad != 0.0)
