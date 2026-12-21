# SPDX-License-Identifier: BSD-3-Clause
"""Contract: ``loglog_integral`` integrates exactly what ``resample_template`` interpolates.

``resample_template`` interpolates the tabulated quantity ``F`` log-log between positive
node pairs and falls back to ``F`` linear in ``t = ln x`` on any segment with a
non-positive endpoint. ``loglog_integral(x, y, weight_power=p)`` integrates
``y = F * x**p`` with that same segmentwise interpolant: the log-log power law where
both nodes are positive, the exact integral of ``F`` linear in ``t = ln x`` otherwise.
So the integral of a template equals the integral of its resampling even when the
template carries an exactly zero node (the Nenkova torus: first node at 100 A, #3107).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.utils.grid_interp import loglog_integral, resample_template

pytestmark = pytest.mark.contract

_C_AA = 2.99792458e18  # Angstrom * Hz, the value of tengri.utils.physics_constants.C_AA
_DENSE = 400_000


def _old_loglog_integral(x: np.ndarray, y: np.ndarray) -> float:
    """Pre-#3107 implementation: trapezoid in x on segments with a non-positive endpoint."""
    x0, x1 = x[:-1], x[1:]
    y0, y1 = y[:-1], y[1:]
    positive = (y0 > 0.0) & (y1 > 0.0)
    y0_safe = np.where(positive, y0, 1.0)
    y1_safe = np.where(positive, y1, 1.0)
    a = np.log(x1 / x0)
    u = a + np.log(y1_safe) - np.log(y0_safe)
    small = np.abs(u) < 0.05
    u_safe = np.where(small, 1.0, u)
    series = 1.0 + u * (
        1.0 / 2.0
        + u
        * (
            1.0 / 6.0
            + u
            * (
                1.0 / 24.0
                + u * (1.0 / 120.0 + u * (1.0 / 720.0 + u * (1.0 / 5040.0 + u / 40320.0)))
            )
        )
    )
    ratio = np.where(small, series, np.expm1(u_safe) / u_safe)
    power_law = x0 * y0_safe * a * ratio
    trapezoid = 0.5 * (y0 + y1) * (x1 - x0)
    return float(np.sum(np.where(positive, power_law, trapezoid)))


def _dense_integral(x: np.ndarray, y: np.ndarray) -> float:
    """Trapezoid-in-x of ``resample_template`` on a dense geometric grid."""
    dense = np.geomspace(x[0], x[-1], _DENSE)
    res = np.asarray(resample_template(jnp.asarray(dense), jnp.asarray(x), jnp.asarray(y)))
    return float(np.trapezoid(res, dense))


def _template_zero_first():
    x = np.geomspace(100.0, 1.0e7, 30)
    y = np.zeros_like(x)
    y[1:] = x[1:] ** -0.7
    return x, y


def test_zero_first_node_matches_the_resampled_spectrum():
    """The integral of a zero-node template equals the integral of its resampling."""
    x, y = _template_zero_first()
    got = float(loglog_integral(jnp.asarray(x), jnp.asarray(y)))
    want = _dense_integral(x, y)
    assert abs(got / want - 1.0) < 1e-6, f"new integral {got} vs dense resampled {want}"
    old = _old_loglog_integral(x, y)
    assert abs(old / want - 1.0) > 1e-4, (
        f"old trapezoid answer {old} is not demonstrably different from {want}: bug not documented"
    )


def test_weight_power_minus_2_matches_the_resampled_weighted_spectrum():
    """y = L_nu * c / lambda**2 (p = -2) integrates the resampled, weighted spectrum."""
    x, y = _template_zero_first()
    y_w = y * _C_AA / x**2
    got = float(loglog_integral(jnp.asarray(x), jnp.asarray(y_w), weight_power=-2.0))
    dense = np.geomspace(x[0], x[-1], _DENSE)
    res = np.asarray(resample_template(jnp.asarray(dense), jnp.asarray(x), jnp.asarray(y)))
    want = float(np.trapezoid(res * _C_AA / dense**2, dense))
    assert abs(got / want - 1.0) < 1e-6, f"weighted integral {got} vs dense resampled {want}"


def test_zero_node_in_middle_and_at_last():
    """Non-positive endpoints in the middle and at the last node integrate correctly."""
    x = np.geomspace(100.0, 1.0e7, 30)
    y = x**-0.7
    y[len(y) // 2] = 0.0
    y[-1] = 0.0
    got = float(loglog_integral(jnp.asarray(x), jnp.asarray(y)))
    want = _dense_integral(x, y)
    assert abs(got / want - 1.0) < 1e-6, f"new integral {got} vs dense resampled {want}"


def test_descending_x_returns_minus_the_ascending_value():
    """Descending x keeps the sign convention: the negative of the ascending integral."""
    x = np.geomspace(100.0, 1.0e7, 30)
    y = x**-0.7
    y[0] = 0.0
    got = float(loglog_integral(jnp.asarray(x[::-1]), jnp.asarray(y[::-1])))
    want = float(loglog_integral(jnp.asarray(x), jnp.asarray(y)))
    assert got == pytest.approx(-want, rel=1e-12), f"{got} vs {-want}"


def test_weight_power_touches_nothing_on_a_positive_template():
    """Positive segments are bit-for-bit unchanged, so the weight is invisible there."""
    x = np.geomspace(100.0, 1.0e7, 30)
    y = x**-0.7
    got0 = float(loglog_integral(jnp.asarray(x), jnp.asarray(y), weight_power=0.0))
    gotm2 = float(loglog_integral(jnp.asarray(x), jnp.asarray(y), weight_power=-2.0))
    assert got0 == gotm2, f"weight_power=0 gives {got0}, -2 gives {gotm2}"


def test_gradient_wrt_y_is_finite_with_a_zero_node():
    """No log of a node value anywhere, so the VJP is finite across the zero segment."""
    x = jnp.asarray(np.geomspace(100.0, 1.0e7, 30))
    y = jnp.asarray(np.zeros(30)).at[1:].set(jnp.asarray(x[1:] ** -0.7))

    def total(yy):
        return loglog_integral(x, yy)

    g = np.asarray(jax.grad(total)(y))
    assert np.all(np.isfinite(g)), f"non-finite VJP: {g}"
    assert np.any(g != 0.0), "VJP collapsed to zero -- a zero gradient is as unusable as a NaN one"


def test_native_bolometric_np_matches_jax_on_nenkova_tau30():
    """The NumPy twin and the JAX path agree on the Nenkova torus at tau 30."""
    try:
        from tengri.components.agn.torus import _find_nenkova_grid, _load_nenkova_arrays

        grid_path = _find_nenkova_grid()
    except (ImportError, FileNotFoundError):
        pytest.skip("Nenkova grid data absent")
    raw = _load_nenkova_arrays(grid_path)
    i_tau = int(np.argmin(np.abs(raw["tau_axis"] - 30.0)))
    wave = raw["wavelength"]
    lnu = raw["template"][i_tau]
    from tengri.components.agn._template_grid import (
        native_bolometric_nu,
        native_bolometric_nu_np,
    )

    got = float(native_bolometric_nu(jnp.asarray(lnu), jnp.asarray(wave)))
    want = float(native_bolometric_nu_np(lnu, wave))
    assert abs(got - want) <= 1e-12 * abs(want), f"JAX {got} vs NumPy {want}"


def test_trapezoid_option_keeps_pcigales_rule_on_non_positive_segments():
    """``nonpositive="trapezoid"`` is the old rule (the SKIRTOR polar reference ``R`` keeps it)."""
    x, y = _template_zero_first()
    old = _old_loglog_integral(x, y)
    kept = float(loglog_integral(jnp.asarray(x), jnp.asarray(y), nonpositive="trapezoid"))
    assert kept == pytest.approx(old, rel=1e-12)
    exact = float(loglog_integral(jnp.asarray(x), jnp.asarray(y)))
    assert abs(exact - old) / old > 1e-4
    with pytest.raises(ValueError, match="nonpositive"):
        loglog_integral(jnp.asarray(x), jnp.asarray(y), nonpositive="chord")
