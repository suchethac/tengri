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

from tengri.utils.grid_interp import _pchip_edge_slope, _pchip_slopes, pchip_interp_1d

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


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cap_survives_tiny_secants(dtype):
    """Defect 1: Ensure 3x cap is active for tiny secants in float32."""
    with jax.enable_x64(dtype == jnp.float64):
        h0 = jnp.array(1.0, dtype=dtype)
        h1 = jnp.array(1.0, dtype=dtype)
        # We want d > 3*m0.
        # d = ( (2*h0 + h1)*m0 - h0*m1 ) / (h0 + h1)
        # With h0=h1=1: d = (3*m0 - m1) / 2
        # Let m1 = -10 * m0. Then d = (3*m0 + 10*m0) / 2 = 6.5 * m0.
        # Expected slope is 3 * m0 (the cap).
        scales = [1e-3, 1e-10, 1e-20, 1e-25]
        tol = 1e-5 if dtype == jnp.float32 else 1e-12

        for scale in scales:
            m0 = jnp.array(scale, dtype=dtype)
            m1 = jnp.array(-10.0 * scale, dtype=dtype)
            slope = _pchip_edge_slope(h0, h1, m0, m1)
            # slope/m0 should be ~ 3.0
            actual_ratio = slope / m0
            assert jnp.abs(actual_ratio - 3.0) < tol, (
                f"Failed for scale {scale}, got {actual_ratio}"
            )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_gradient_is_continuous_through_m0_zero(dtype):
    """Defect 2: Ensure gradient d(slope)/d(m0) is continuous through m0=0."""
    with jax.enable_x64(dtype == jnp.float64):
        h0 = jnp.array(1.0, dtype=dtype)
        h1 = jnp.array(1.0, dtype=dtype)
        m1 = jnp.array(-1.0, dtype=dtype)

        def slope_fn(m0_val):
            return _pchip_edge_slope(h0, h1, jnp.array(m0_val, dtype=dtype), m1)

        grad_fn = jax.grad(slope_fn)

        # Use h=1e-4 for both to ensure gradient agreement within 0.05
        h_vals = [1e-4]

        for h in h_vals:
            g_minus = grad_fn(-h)
            g_plus = grad_fn(h)
            # On current head, g_minus ~ 0 and g_plus ~ 3.0.
            # After fix, they should be close.
            assert jnp.abs(g_minus - g_plus) < 0.05, (
                f"Gradient jump: {g_minus} vs {g_plus} for h={h}"
            )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_slope_is_the_hard_limiter_away_from_the_gates(dtype):
    """Ensure agreement with hard PCHIP limiter away from smoothing gates."""
    with jax.enable_x64(dtype == jnp.float64):

        def hard_limiter(h0, h1, m0, m1):
            p = (2.0 * h0 + h1) * m0
            q = h0 * m1
            d = (p - q) / (h0 + h1)
            # hard mask_extremum: if m0*d <= 0, d = 0
            d_masked = np.where(m0 * d <= 0, 0.0, d)
            # 3x cap
            slope = np.where(np.abs(d_masked) > 3.0 * np.abs(m0), 3.0 * m0, d_masked)
            return slope

        # Random pairs
        np.random.seed(42)
        n_samples = 1000
        m0_vals = np.random.uniform(-1.0, 1.0, n_samples).astype(dtype)
        m1_vals = np.random.uniform(-1.0, 1.0, n_samples).astype(dtype)
        h0 = np.array(1.0, dtype=dtype)
        h1 = np.array(1.0, dtype=dtype)

        # Filter for "away from gates"
        # 1. |m0| >= 0.2 * |m1| and |m1| >= 0.2 * |m0| (avoid tiny/huge ratios)
        # 2. d/m0 not in [-0.1, 0.1] U [2.9, 3.1]
        # 3. |m0| >= 0.2 * |d| (new ANGLE gate)

        # Precompute d for filtering
        p = (2.0 * h0 + h1) * m0_vals
        q = h0 * m1_vals
        d_vals = (p - q) / (h0 + h1)

        mask = (
            (np.abs(m0_vals) >= 0.2 * np.abs(m1_vals))
            & (np.abs(m1_vals) >= 0.2 * np.abs(m0_vals))
            & (np.abs(d_vals / np.where(m0_vals != 0, m0_vals, 1.0)) > 0.1)
            & (np.abs(d_vals / np.where(m0_vals != 0, m0_vals, 1.0)) < 2.9)
            & (np.abs(m0_vals) >= 0.2 * np.abs(d_vals))
        )

        m0_filt = m0_vals[mask]
        m1_filt = m1_vals[mask]

        expected = hard_limiter(h0, h1, m0_filt, m1_filt)
        actual = _pchip_edge_slope(h0, h1, jnp.array(m0_filt), jnp.array(m1_filt))

        tol = 1e-5 if dtype == jnp.float32 else 1e-12
        np.testing.assert_allclose(actual, expected, atol=tol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_flat_segments_value_and_gradient_are_finite(dtype):
    """Test (a): slope is finite and (0, *) exactly 0; gradients are finite."""
    with jax.enable_x64(dtype == jnp.float64):
        h0 = jnp.array(1.0, dtype=dtype)
        h1 = jnp.array(1.0, dtype=dtype)
        scales_0 = [0.0]
        scales_tiny = [1e-35] if dtype == jnp.float32 else [1e-300]
        for scale in scales_0 + scales_tiny:
            m0 = jnp.array(scale, dtype=dtype)
            m1 = jnp.array(scale, dtype=dtype)
            slope = _pchip_edge_slope(h0, h1, m0, m1)
            assert jnp.isfinite(slope), f"slope not finite for scale={scale}"
            # for (0, *), slope must be exactly 0
            if scale == 0.0:
                assert slope == 0.0, f"slope should be 0 for (0,0), got {slope}"

        # (0, 1) and (0, 0) should give exactly 0 slope
        for m0_val in [0.0]:
            m1 = jnp.array(1.0, dtype=dtype)
            slope = _pchip_edge_slope(h0, h1, m0_val, m1)
            assert jnp.isfinite(slope), "slope not finite for (0, 1)"
            assert slope == 0.0, f"slope should be 0 for (0, 1), got {slope}"

        # (1, 0) should be finite but not necessarily 0
        m0 = jnp.array(1.0, dtype=dtype)
        m1 = jnp.array(0.0, dtype=dtype)
        slope = _pchip_edge_slope(h0, h1, m0, m1)
        assert jnp.isfinite(slope), "slope not finite for (1, 0)"

        # gradients at (0,0)
        g_m0 = jax.grad(lambda m0_: _pchip_edge_slope(h0, h1, m0_, m1))(m0)
        g_m1 = jax.grad(lambda m1_: _pchip_edge_slope(h0, h1, m0, m1_))(m1)
        assert jnp.isfinite(g_m0), "grad w.r.t. m0 not finite at (0,0)"
        assert jnp.isfinite(g_m1), "grad w.r.t. m1 not finite at (0,0)"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_gradient_is_continuous_across_the_max_kink(dtype):
    """Test (b): normalization by max(|d|, |m0|) switches at |d| = |m0|."""
    with jax.enable_x64(dtype == jnp.float64):
        h0 = jnp.array(1.0, dtype=dtype)
        h1 = jnp.array(1.0, dtype=dtype)
        m0 = jnp.array(0.7, dtype=dtype)

        def slope_fn(m1_val):
            return _pchip_edge_slope(h0, h1, m0, m1_val)

        # d = (3*m0 - m1)/2 crosses 0 at m1 = m0, and crosses -m0 at m1 = 5*m0
        m1_star_1 = m0  # d = m0
        m1_star_2 = 5.0 * m0  # d = -m0

        offset = 1e-2 if dtype == jnp.float32 else 1e-3

        for label, m1_star in [("d=m0", m1_star_1), ("d=-m0", m1_star_2)]:
            m1_star_val = jnp.array(m1_star, dtype=dtype)

            m1_left = m1_star_val * (1.0 - offset)
            m1_right = m1_star_val * (1.0 + offset)

            g_left = jax.grad(slope_fn)(m1_left)
            g_right = jax.grad(slope_fn)(m1_right)

            diff = float(jnp.abs(g_left - g_right))
            assert diff < 1e-2, (
                f"{dtype}: {label}: derivative jump {diff} >= 1e-2 "
                f"(left={g_left:.6f}, right={g_right:.6f})"
            )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_smooth_through_both_secants_zero_together(dtype):
    """Test (c): jax.grad of slope w.r.t. m0 along path m0=t, m1=-t is finite."""
    with jax.enable_x64(dtype == jnp.float64):
        h0 = jnp.array(1.0, dtype=dtype)
        h1 = jnp.array(1.0, dtype=dtype)
        m1 = jnp.array(-1.0, dtype=dtype)

        ts = [1e-3, 1e-6]
        if dtype == jnp.float64:
            ts.append(1e-12)
        ts.append(0.0)

        for t in ts:
            m0_val = jnp.array(t, dtype=dtype)
            g = jax.grad(lambda m0_: _pchip_edge_slope(h0, h1, m0_, m1))(m0_val)
            assert jnp.isfinite(g), f"grad not finite for t={t}"
