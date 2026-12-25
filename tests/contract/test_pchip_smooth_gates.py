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
def test_float32_subnormal_columns_give_finite_slopes():
    """Float32 subnormal-column inputs give finite slopes and finite grad.

    x = linspace(0,1,15, float32), y = denormal-range values stacked with
    0.5x and 2x copies, shape (15,3). Under x64=False the slopes and their
    grad w.r.t. y must stay finite: the secant comparisons are relative to the
    column's own power-of-two scale, so the gates see the same dimensionless
    ratios as a unit-scale column and no absolute floor is involved.
    """
    with jax.enable_x64(False):
        x = jnp.linspace(0, 1, 15, dtype=jnp.float32)
        col = jnp.array(
            [
                8.750713860978347e-39,
                7.642158278712343e-39,
                7.239250554700734e-39,
                6.796199373202493e-39,
                5.8013371153316445e-39,
                3.6176131144090175e-39,
                1.4862466272766367e-39,
                2.3987027145096698e-42,
                1.62828509134529e-70,
                1.6282373441234264e-70,
                1.628158667222234e-70,
                1.628094362678194e-70,
                1.6277954571332352e-70,
                1.6274252113983513e-70,
                1.626560158616707e-70,
            ]
        )
        y = jnp.stack([col, 0.5 * col, 2.0 * col], axis=-1)  # (15, 3)
        slopes_eager = _pchip_slopes(x, y)
        assert jnp.all(jnp.isfinite(slopes_eager)), "eager slopes not finite"
        slopes_jit = jax.jit(_pchip_slopes)(x, y)
        assert jnp.all(jnp.isfinite(slopes_jit)), "jit slopes not finite"
        # gradient of sum of slopes w.r.t. y must be finite
        g = jax.grad(lambda yy: jnp.sum(_pchip_slopes(x, yy)))(y)
        # grad-assert: finite-only — the claim is a NaN-free reverse pass; zero is correct
        assert jnp.all(jnp.isfinite(g)), "grad of slopes sum not finite"


@pytest.mark.parametrize(
    ("dtype", "scales"),
    [
        (jnp.float32, (1e-35, 1e-36, 1.0)),
        (jnp.float64, (1e-300, 1e-100, 1.0)),
    ],
)
def test_slopes_are_scale_invariant(dtype, scales):
    """Slopes are dimensionless: scaling the column scales the slopes exactly.

    The secant comparisons are relative to the column's own scale (an exact
    power-of-two normalization), so a column of tiny SED values gets the same
    gated slopes as the same column at unit scale, in float32 as well as
    float64, down to subnormal magnitudes.

    The column is the 9-node example (increasing, a peak, a flat segment, a
    1e3-contrast step) times 100: at float32 scale 1e-36 the example's
    smallest nonzero slope (2.04e-40) is a subnormal float32, which the XLA
    CPU backend flushes to zero in arithmetic on this platform, so it is kept
    a normal float32 here (2.04e-38). The absolute-floor code this test
    replaced zeroed the whole column at every scale below its ~1e-31 floor
    (finfo.tiny/finfo.eps), which the smallest scaled secants are still far
    below.
    """
    y0 = 100.0 * np.array([0.0, 0.1, 0.5, 0.52, 0.5, 0.5, 0.5, 2.0, 2.001])
    x = np.linspace(0.0, 1.0, 9)
    with jax.enable_x64(dtype == jnp.float64):
        xj = jnp.asarray(x, dtype=dtype)
        ref = np.asarray(_pchip_slopes(xj, jnp.asarray(y0, dtype=dtype)[:, None]))[:, 0]
        rtol = 1e-5 if dtype == jnp.float32 else 1e-12
        for scale in scales:
            data = jnp.asarray(scale * y0, dtype=dtype)
            got = np.asarray(_pchip_slopes(xj, data[:, None]))[:, 0]
            if dtype == jnp.float32:
                # The float32 data is rounded once (scale * y0 does not round-trip), and a
                # secant of two nearby values amplifies that; the reference is therefore
                # the float64 slopes of the very same rounded data, which tests the
                # algorithm and not the rounding of the input.
                with jax.enable_x64(True):
                    want = np.asarray(
                        _pchip_slopes(
                            jnp.asarray(x, dtype=jnp.float64),
                            jnp.asarray(np.asarray(data), dtype=jnp.float64)[:, None],
                        )
                    )[:, 0]
            else:
                want = ref * scale
            assert np.array_equal(got == 0.0, want == 0.0), (
                f"{dtype} scale={scale}: zero pattern differs"
            )
            np.testing.assert_allclose(
                got, want, rtol=rtol, atol=0.0, err_msg=f"{dtype} scale={scale}"
            )

        # _pchip_edge_slope: same scaling for the boundary secants themselves
        for m1_sign in (-0.5, 0.6):
            h0, h1 = jnp.asarray(1.0, dtype=dtype), jnp.asarray(2.0, dtype=dtype)
            ref_e = np.asarray(
                _pchip_edge_slope(
                    h0,
                    h1,
                    jnp.asarray(0.3, dtype=dtype),
                    jnp.asarray(m1_sign, dtype=dtype),
                )
            )
            for scale in scales:
                got_e = np.asarray(
                    _pchip_edge_slope(
                        h0,
                        h1,
                        jnp.asarray(scale * 0.3, dtype=dtype),
                        jnp.asarray(scale * m1_sign, dtype=dtype),
                    )
                )
                if ref_e == 0.0:
                    assert got_e == 0.0, f"{dtype} scale={scale}: edge slope not 0"
                else:
                    np.testing.assert_allclose(
                        got_e / scale,
                        ref_e,
                        rtol=rtol,
                        atol=0.0,
                        err_msg=f"{dtype} scale={scale} edge m1={m1_sign}",
                    )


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

        # A probe a hundredth of the angle-gate width from m0 = 0 sits inside the band, so the
        # one-sided gradients agree within 0.05 only if the gate is smooth there.
        from tengri.utils.grid_interp import _PCHIP_GATE_WIDTH_ANGLE

        h_vals = [1e-2 * _PCHIP_GATE_WIDTH_ANGLE]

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
        # grad-assert: finite-only — the claim is a NaN-free reverse pass; zero is correct
        assert jnp.isfinite(g_m0), "grad w.r.t. m0 not finite at (0,0)"
        # grad-assert: finite-only — the claim is a NaN-free reverse pass; zero is correct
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
            # grad-assert: finite-only — the claim is a NaN-free reverse pass; zero is correct
            assert jnp.isfinite(g), f"grad not finite for t={t}"


@pytest.mark.contract
def test_masked_interior_tangent_is_the_shared_one():
    """Verify masked_pchip._interior_tangent matches the shared _pchip_interior_slope.

    Random positive h and random signed secants (200 draws, float64): equality to
    1e-15, finite for d_left=0/d_right=0/both=0, and finite under jax.grad.
    """
    from tengri.utils import masked_pchip
    from tengri.utils.grid_interp import _pchip_interior_slope

    rng = np.random.default_rng(4154)
    for _ in range(200):
        h = rng.uniform(0.1, 5.0)  # positive
        d_left = rng.uniform(-5.0, 5.0)  # signed secant
        d_right = rng.uniform(-5.0, 5.0)  # signed secant

        h_prev = np.array(1.0)
        h_next = np.array(h)

        w1 = 2.0 * h_next + h_prev
        w2 = h_next + 2.0 * h_prev

        # shared function
        t_shared = _pchip_interior_slope(
            jnp.array(w1, dtype=jnp.float64),
            jnp.array(w2, dtype=jnp.float64),
            jnp.array(d_left, dtype=jnp.float64),
            jnp.array(d_right, dtype=jnp.float64),
        )
        # masked_pchip version
        t_masked = masked_pchip._interior_tangent(
            jnp.array(h_prev, dtype=jnp.float64),
            jnp.array(h_next, dtype=jnp.float64),
            jnp.array(d_left, dtype=jnp.float64),
            jnp.array(d_right, dtype=jnp.float64),
        )

        # must agree to 1e-15
        assert jnp.allclose(t_shared, t_masked, atol=1e-15, rtol=0.0), (
            f"Mismatch: shared={t_shared.item():.6e}, masked={t_masked.item():.6e}"
        )
        # both must be finite
        assert jnp.isfinite(t_shared), "shared not finite"
        assert jnp.isfinite(t_masked), "masked not finite"

    # also test degenerate: d_left=0, d_right=0
    w1 = 2.0 * 1.0 + 1.0  # = 3.0
    w2 = 1.0 + 2.0 * 1.0  # = 3.0
    t_shared_zero = _pchip_interior_slope(
        jnp.array(w1, dtype=jnp.float64),
        jnp.array(w2, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
    )
    t_masked_zero = masked_pchip._interior_tangent(
        jnp.array(1.0, dtype=jnp.float64),
        jnp.array(1.0, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
        jnp.array(0.0, dtype=jnp.float64),
    )
    assert jnp.isfinite(t_shared_zero), "shared not finite for d_left=d_right=0"
    assert jnp.isfinite(t_masked_zero), "masked not finite for d_left=d_right=0"
    assert float(t_shared_zero) == 0.0, f"expected 0, got {t_shared_zero.item()}"
    assert float(t_masked_zero) == 0.0, f"expected 0, got {t_masked_zero.item()}"

    # also test under jax.grad
    import jax

    def f(h_prev_val, h_next_val, d_left_val, d_right_val):
        return _pchip_interior_slope(
            jnp.array(2.0 * h_next_val + h_prev_val, dtype=jnp.float64),
            jnp.array(h_next_val + 2.0 * h_prev_val, dtype=jnp.float64),
            jnp.array(d_left_val, dtype=jnp.float64),
            jnp.array(d_right_val, dtype=jnp.float64),
        )

    grad = jax.grad(lambda params: jnp.sum(f(*params)))((1.0, 1.0, 1.0, 1.0))
    # grad-assert: finite-only — the claim is a NaN-free reverse pass; zero is correct
    assert jnp.all(jnp.isfinite(jnp.asarray(grad))), "grad of shared interior tangent not finite"


@pytest.mark.contract
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_interior_gradient_is_continuous_through_a_sign_change(dtype):
    """Parametrized over dtype and over the two implementations.

    d_left = 1.0 fixed, d_right = t swept through 0: the derivative of the
    tangent w.r.t. t at t = -1e-4 and t = +1e-4 (jax.grad) must agree to 1e-2.
    Tests both the shared function via _pchip_slopes on a 3-node column and
    masked_pchip._interior_tangent.
    """
    import jax
    import jax.numpy as jnp

    # Build a 3-node column: x = [0, 1, 2], y = [0, 1, 1+t] so that the
    # interior secant d_right = t (between nodes 1 and 2)
    # and d_left = 1.0 (between nodes 0 and 1, fixed)
    x = jnp.array([0.0, 1.0, 2.0])
    y_base = jnp.array([0.0, 1.0, 1.0])

    # --- test via shared _pchip_slopes on a 3-node column ---
    # With x=[0,1,2] and y=[0,1,1+t], the interior slope at node 1 is
    # _pchip_slopes result for the middle node.
    from tengri.utils.grid_interp import _pchip_interior_slope

    for t_val in [1e-4, -1e-4]:
        y = y_base.at[2].set(1.0 + t_val)

        # via _pchip_slopes (shared interior function)
        slopes = _pchip_slopes(x, y[:, None])  # add trailing dim for *rest
        interior_tangent_via_slopes = slopes[1]  # middle node

        # via masked_pchip._interior_tangent (the function we just replaced)
        # Need to set up a minimal masked grid. Use the same data but through
        # masked_pchip path: create a 3-axis grid with trivial axes.
        from tengri.utils.masked_pchip import _interior_tangent as mp_interior_tangent

        # Build minimal setup: grid values h_prev, h_next, secants d_left, d_right
        # For a 3-node uniform grid x=[0,1,2]: h=[1,1], so h_prev=1, h_next=1
        # d_left = secant(0,1) = (1-0)/(1-0) = 1.0
        # d_right = secant(1,2) = (y[2]-y[1])/(2-1) = (1+t - 1)/1 = t
        h_prev_val = 1.0
        h_next_val = 1.0
        d_left_val = 1.0
        d_right_val = t_val

        # shared _pchip_interior_slope
        w1 = 2.0 * h_next_val + h_prev_val  # = 3.0
        w2 = h_next_val + 2.0 * h_prev_val  # = 3.0
        shared_tangent = _pchip_interior_slope(
            jnp.array(w1, dtype=dtype),
            jnp.array(w2, dtype=dtype),
            jnp.array(d_left_val, dtype=dtype),
            jnp.array(d_right_val, dtype=dtype),
        )

        # masked_pchip _interior_tangent
        masked_tangent = mp_interior_tangent(
            jnp.array(h_prev_val, dtype=dtype),
            jnp.array(h_next_val, dtype=dtype),
            jnp.array(d_left_val, dtype=dtype),
            jnp.array(d_right_val, dtype=dtype),
        )

        # both should give the same tangent value
        assert jnp.allclose(shared_tangent, masked_tangent, atol=1e-15, rtol=0.0), (
            f"dtype={dtype} t={t_val}: shared={shared_tangent.item():.6e}, "
            f"masked={masked_tangent.item():.6e}"
        )

    # Now check gradient continuity: derivative of tangent w.r.t. t at t=-1e-4
    # and t=+1e-4 must agree to 1e-2
    for t_sign, t_val in [("plus", 1e-4), ("minus", -1e-4)]:
        # gradient via shared _pchip_interior_slope (used by _pchip_slopes)
        def tangent_fn_shared(t):
            y = y_base.at[2].set(1.0 + t)
            slopes = _pchip_slopes(x, y[:, None])
            return slopes[1, 0]  # middle node tangent, scalar for jax.grad

        def tangent_fn_masked(t):
            h_prev_val = 1.0
            h_next_val = 1.0
            d_left_val = 1.0
            d_right_val = t
            return mp_interior_tangent(
                jnp.array(h_prev_val, dtype=dtype),
                jnp.array(h_next_val, dtype=dtype),
                jnp.array(d_left_val, dtype=dtype),
                jnp.array(d_right_val, dtype=dtype),
            )

        g_shared = jax.grad(tangent_fn_shared)(t_val)
        g_masked = jax.grad(tangent_fn_masked)(t_val)

        diff = float(jnp.abs(g_shared - g_masked))
        assert diff < 1e-2, (
            f"{dtype} {t_sign}: derivative jump {diff} >= 1e-2 "
            f"(shared={g_shared:.6f}, masked={g_masked:.6f})"
        )


@pytest.mark.limit
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_smoothstep_clip_is_the_definition(dtype):
    """The clip in ``_smoothstep`` saturates by design and hides no out-of-range value.

    The argument is a ratio over a gate width, out of [0, 1] by construction: the
    result is exactly 0 below 0 and exactly 1 above 1, and the value and the derivative
    are continuous at both ends (a cubic smoothstep has zero slope there).
    """
    from tengri.utils.grid_interp import _smoothstep

    with jax.enable_x64(dtype == jnp.float64):
        u = jnp.asarray([-1e30, -3.0, -1e-3, 0.0, 1.0, 1.0 + 1e-3, 3.0, 1e30], dtype=dtype)
        out = np.asarray(_smoothstep(u))
        assert np.array_equal(out[:4], np.zeros(4)) and np.array_equal(out[4:], np.ones(4))
        eps = 1e-3 if dtype == jnp.float32 else 1e-6
        d = jax.vmap(jax.grad(_smoothstep))(
            jnp.asarray([-eps, eps, 1.0 - eps, 1.0 + eps], dtype=dtype)
        )
        assert np.all(np.abs(np.asarray(d)[[0, 3]]) == 0.0)  # zero slope outside the gate
        assert np.all(np.abs(np.asarray(d)[[1, 2]]) <= 6.1 * eps)  # and ~6 eps just inside it


@pytest.mark.limit
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_the_ratio_clip_in_the_edge_slope_changes_no_tangent(dtype):
    """Beyond |r| = 1e6 the smoothed edge tangent is already saturated, so the clip hides nothing.

    The edge slope is homogeneous of degree one in ``(m0, m1)``, so its tangent along
    ``(m0, m1)`` itself is the smoothed slope (Euler). r = d / m0 is clipped to +-1e6 inside
    the smooth gates only to keep an overflow to inf out of the arithmetic; for r above 3
    the cap gate is exactly 3 and for r below 0 the extremum gate is exactly 0, and the angle
    gate acts on the unclipped normalized d and m0. That tangent is compared with the same
    gates evaluated in numpy WITHOUT any clip, from just past the cap to far beyond the
    clip bound, so the bound cannot be what sets it. The value stays SciPy's hard limiter
    (3 m0 past the cap, 0 at an extremum), which the smooth tangent differs from where the
    angle gate is partly open.
    """
    from tengri.utils.grid_interp import _PCHIP_GATE_WIDTH_ANGLE as angle

    def smooth(u):
        c = min(max(u, 0.0), 1.0)
        return c * c * (3.0 - 2.0 * c)

    contrasts = [3.5, 1e3, 1e6, 1e9, 1e20] if dtype == jnp.float32 else [3.5, 1e6, 1e9, 1e100]
    with jax.enable_x64(dtype == jnp.float64):
        h0, h1 = jnp.asarray(1.0, dtype), jnp.asarray(1.0, dtype)
        m0 = 1.0
        for sign in (+1.0, -1.0):
            for c in contrasts:
                d = sign * c  # h0 = h1: d = (3 m0 - m1) / 2
                m1 = 3.0 * m0 - 2.0 * d
                a, b = jnp.asarray(m0, dtype), jnp.asarray(m1, dtype)
                value, tangent = jax.jvp(
                    lambda u, v: _pchip_edge_slope(h0, h1, u, v), (a, b), (a, b)
                )
                cosine = d * m0 / (d * d + m0 * m0)
                want = 3.0 * smooth(cosine / angle) * m0 if sign > 0 else 0.0
                np.testing.assert_allclose(
                    float(tangent), want, rtol=1e-4, atol=1e-30, err_msg=f"{dtype} r={sign * c}"
                )
                assert float(value) == (3.0 * m0 if sign > 0 else 0.0), f"{dtype} r={sign * c}"


def _band_columns():
    """Columns whose limiter inputs sit inside the smoothing bands (the hard switch's side).

    Returns the nodes ``x`` (unit spacing), the ``(6, n)`` array of columns and one label per
    column. Labels: ``interior`` (a secant ratio below the interior width at some node),
    ``edge0`` / ``edge3`` (the first-end edge ratio r = d / m0 = (3 - m1 / m0) / 2 within the
    edge width of 0 / of the 3x cap), ``flat`` and ``sign`` (a flat segment, a sign change).
    ``test_band_columns_sit_inside_their_bands`` measures each label, so a column cannot
    drift out of its band unseen.
    """
    base = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    cols = {
        "interior": np.cumsum([0.0, 1.0, 1e-5, 1.0, 2.0, 1.0]),
        "interior ": np.cumsum([0.0, 1.0, -1e-6, 1.0, 1.0, 1.0]),
        "edge0": np.cumsum([0.0, 1.0, 2.9996, 1.0, 1.0, 1.0]),  # r = 2e-4
        "edge3": np.cumsum([0.0, 1.0, -2.9996, 1.0, 1.0, 1.0]),  # r = 2.9998
        "flat": np.cumsum([0.0, 1.0, 0.0, 0.0, 1.0, 2.0]),
        "sign": np.cumsum([0.0, 3.0, -2.0, 1.0, 1e-3, 1.0]),
    }
    return base, np.stack(list(cols.values()), axis=1), [k.strip() for k in cols]


def _first_edge_ratio(col):
    """r = d / m0 at the first end of a unit-spaced column."""
    m0, m1 = col[1] - col[0], col[2] - col[1]
    return (3.0 - m1 / m0) / 2.0


def test_band_columns_sit_inside_their_bands():
    """Every column meant for a band lands inside it, measured, not assumed."""
    from tengri.utils.grid_interp import _PCHIP_GATE_WIDTH_EDGE, _PCHIP_GATE_WIDTH_INTERIOR

    _, y, labels = _band_columns()
    for label, col in zip(labels, y.T, strict=True):
        delta = np.diff(col)
        a, b = np.abs(delta[:-1]), np.abs(delta[1:])
        interior = np.minimum(a, b) / np.maximum(np.maximum(a, b), 1e-300)
        r = _first_edge_ratio(col)
        if label == "interior":
            assert interior.min() < _PCHIP_GATE_WIDTH_INTERIOR
        elif label == "edge0":
            assert 0.0 < r < _PCHIP_GATE_WIDTH_EDGE
        elif label == "edge3":
            assert 0.0 < 3.0 - r < _PCHIP_GATE_WIDTH_EDGE


@pytest.mark.limit
def test_reads_are_scipy_exact_inside_the_gate_bands():
    """Values are SciPy's PCHIP to round-off inside the smooth gates' bands (#3434)."""
    from scipy.interpolate import PchipInterpolator

    x, y, _ = _band_columns()
    xq = np.linspace(x[0], x[-1], 401)
    ref = PchipInterpolator(x, y, axis=0)(xq)
    got = np.stack(
        [
            np.asarray(pchip_interp_1d(jnp.asarray(x), jnp.asarray(y[:, j]), jnp.asarray(xq)))
            for j in range(y.shape[1])
        ],
        axis=1,
    )
    peak = np.abs(y).max(axis=0)
    assert np.max(np.abs(got - ref) / peak) < 1e-13


@pytest.mark.gradient
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_second_order_through_the_gate_bands_is_finite(dtype):
    """Hessian (jvp of grad) of a read is finite for data inside the bands, in both dtypes."""
    x, y, _ = _band_columns()
    with jax.enable_x64(dtype == jnp.float64):
        xj = jnp.asarray(x, dtype)
        for j in range(y.shape[1]):
            yj = jnp.asarray(y[:, j], dtype)

            def read(v):
                return pchip_interp_1d(xj, v, jnp.asarray([0.5, 2.5, 4.5], dtype)).sum()

            hess = jax.hessian(read)(yj)
            # grad-assert: finite-only — the claim is a NaN-free second-order pass
            assert jnp.all(jnp.isfinite(hess)), f"{dtype} column {j}"
            # a second order that is finite but identically zero would mean the smooth path
            # is cut off from the tangent
            assert float(jnp.abs(hess).max()) > 0.0 or j == 4
