# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the JP radio-aging kernel.

See: Jaffe, W. J., & Perola, G. C. 1973, MNRAS, 161, 323
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.radio.radio_jp_kernel import jp_kernel

#: Frequency-ratio grid used by the array-shape tests (b) and (c).
_X_POINTS = jnp.geomspace(1e-3, 1e2, 200)

#: Injection indices swept by the shape and monotonicity tests.
_ALPHAS = (0.5, 0.7, 0.9)


@pytest.mark.unit
def test_jp_factor_at_small_x_is_one():
    """Test (a): at x = nu/nu_break = 1e-6 the JP factor is 1 within 2e-3
    for alpha_inj in {0.5, 0.7, 0.9}.

    The JP kernel should return a factor approaching 1 when nu << nu_break,
    i.e. no aging effect.
    """
    for alpha in _ALPHAS:
        factor = jp_kernel(nu_hz=1e-6, nu_break_hz=1.0, alpha_inj=alpha)
        assert abs(factor - 1.0) < 2e-3, (
            f"alpha_inj={alpha}: factor at x=1e-6 is {factor}, expected ~1 within 2e-3"
        )


@pytest.mark.unit
def test_jp_factor_array_matches_scalar_calls():
    """Test (b): one array call over jnp.geomspace(1e-3, 1e2, 200) returns
    shape (200,) and equals the scalar calls elementwise at rtol 1e-12.

    The kernel must broadcast nu_hz of any shape against scalar
    nu_break_hz and return nu_hz's shape.
    """
    factors_array = jp_kernel(nu_hz=_X_POINTS, nu_break_hz=1.0, alpha_inj=0.7)
    assert factors_array.shape == (200,), (
        f"array call returned shape {factors_array.shape}, expected (200,)"
    )
    for i in range(_X_POINTS.shape[0]):
        factor_scalar = jp_kernel(nu_hz=float(_X_POINTS[i]), nu_break_hz=1.0, alpha_inj=0.7)
        assert jnp.allclose(factors_array[i], factor_scalar, rtol=1e-12), (
            f"index {i}: array {factors_array[i]} != scalar {factor_scalar}"
        )


@pytest.mark.unit
def test_jp_factor_monotonically_non_increasing():
    """Test (c): the factor is monotonically non-increasing over the full
    jnp.geomspace(1e-3, 1e2, 200) array in one array call, for
    alpha_inj in {0.5, 0.7, 0.9}.

    As frequency increases relative to the break (x = nu/nu_break >> 1),
    synchrotron aging steepens the spectrum, so the multiplicative factor
    should decrease monotonically with x.
    """
    for alpha in _ALPHAS:
        factors = jp_kernel(nu_hz=_X_POINTS, nu_break_hz=1.0, alpha_inj=alpha)
        diffs = jnp.diff(factors)
        assert jnp.all(diffs <= 1e-12), (
            f"alpha_inj={alpha}: factor not monotonically non-increasing; "
            f"min diff = {float(jnp.min(diffs))}"
        )


@pytest.mark.gradient
def test_jp_factor_grad_log_nu_break_finite_nonzero():
    """Test (d): under jax.jit(jax.grad), the factor's gradient w.r.t. log
    nu_break at x = 1 is finite and non-zero.

    At x = nu/nu_break = 1 (i.e. nu = nu_break), the factor depends on
    nu_break, and its gradient should be finite and non-zero, confirming
    the kernel is differentiable via JAX.
    """

    def f(ln_nu_break):
        return jp_kernel(nu_hz=1.0, nu_break_hz=jnp.exp(ln_nu_break), alpha_inj=0.7)

    grad = jax.jit(jax.grad(f))(jnp.log(1.0))

    assert jnp.isfinite(grad), f"gradient at x=1 is not finite: {grad}"
    assert not jnp.allclose(grad, 0.0), (
        f"gradient at x=1 is zero, expected non-zero differentiability signal: {grad}"
    )


@pytest.mark.unit
@pytest.mark.slow
def test_jp_table_matches_independent_integral():
    """Test (e): the JP kernel factor matches an independent scipy quad calculation.

    Computes the aged/unaged factor via the definitions:
      delta = 2*alpha_inj + 1
      aged   = int_0^{pi/2} sin^2(t) int_0^1 F(x/(u^2 sin t)) u^-delta (1-u)^(delta-2) du dt
      unaged = int_0^{pi/2} sin^2(t) int_0^inf   F(x/(u^2 sin t)) u^-delta du dt
      F(y)   = y * int_y^inf K_{5/3}(z) dz

    Uses scipy.integrate.quad with epsrel=1e-6 for both integrals.
    Evaluates at a mix of table nodes and midpoints in log10 x,
    x in {10**-1.0, 10**-0.5, 10**0.0, 10**0.25, 10**0.5, 10**0.75, 10**1.0,
    10**1.1, 10**1.25, 10**1.4, 10**1.5, 10**-0.9} and
    alpha_inj in {0.6, 0.85, 1.1}.
    Asserts |kernel/independent - 1| < 4e-3 (2x the measured maximum, 2.08e-3).
    """
    import numpy as np
    from scipy.integrate import quad
    from scipy.special import kv

    from tengri.components.radio.radio_jp_kernel import jp_kernel

    # Mix of table nodes and midpoints in log10 x, across alpha_inj nodes.
    x_vals = np.array(
        [
            10**-1.0,
            10**-0.5,
            10**0.0,
            10**0.25,
            10**0.5,
            10**0.75,
            10**1.0,
            10**1.1,
            10**1.25,
            10**1.4,
            10**1.5,
            10**-0.9,
        ]
    )
    alpha_vals = np.array([0.6, 0.85, 1.1])

    def F(y):
        """F(y) = y * int_y^inf K_{5/3}(z) dz."""
        if y <= 0:
            return 0.0
        val, _ = quad(lambda z: kv(5.0 / 3.0, z), y, np.inf, epsabs=1e-6, epsrel=1e-6)
        return y * val

    def compute_independent_factor(x, alpha_inj):
        """Compute aged/unaged factor via independent scipy quad integrals."""
        delta = 2.0 * alpha_inj + 1.0

        def aged_u_integrand(u, s):
            arg = x / (u**2 * s)
            if arg <= 0:
                Fval = 0.0
            else:
                Fval = F(arg)
            return Fval * (u ** (-delta)) * ((1.0 - u) ** (delta - 2.0))

        def unaged_u_integrand(u, s):
            arg = x / (u**2 * s)
            if arg <= 0:
                Fval = 0.0
            else:
                Fval = F(arg)
            return Fval * (u ** (-delta))

        def aged_t_integrand(t):
            s = np.sin(t)
            if s <= 0:
                return 0.0
            u_res, _ = quad(
                lambda u: aged_u_integrand(u, s), 0, 1, epsabs=1e-6, epsrel=1e-6, limit=300
            )
            return (s**2) * u_res

        def unaged_t_integrand(t):
            s = np.sin(t)
            if s <= 0:
                return 0.0
            u_res, _ = quad(
                lambda u: unaged_u_integrand(u, s), 0, np.inf, epsabs=1e-6, epsrel=1e-6, limit=300
            )
            return (s**2) * u_res

        aged, _ = quad(aged_t_integrand, 0, np.pi / 2, epsabs=1e-6, epsrel=1e-6, limit=300)
        unaged, _ = quad(unaged_t_integrand, 0, np.pi / 2, epsabs=1e-6, epsrel=1e-6, limit=300)

        if unaged <= 0:
            return 1.0
        return aged / unaged

    # Compute independent factors and kernel factors
    errors = []
    for x in x_vals:
        for alpha in alpha_vals:
            independent = compute_independent_factor(x, alpha)
            kernel = float(jp_kernel(nu_hz=x, nu_break_hz=1.0, alpha_inj=alpha))
            ratio = kernel / independent if independent != 0 else float("inf")
            err = abs(ratio - 1.0)
            errors.append((float(x), alpha, err, kernel, independent))

    # Measured max |kernel/independent - 1| on this table: 2.08e-3; bound at 2x, 1 sig fig.
    tol = 4e-3
    # Assert all errors within tolerance
    for x, alpha, err, _kernel, _independent in errors:
        assert err < tol, (
            f"x={x:.6f}, alpha_inj={alpha}: |kernel/independent-1|={err:.6e} >= tol={tol:.6e}"
        )


@pytest.mark.unit
def test_jp_kernel_extrapolates_linearly_above_grid():
    """Above the grid, log10 of the factor is extrapolated linearly from the last two nodes.

    For log10 x = 2.5 (beyond the last grid node at log10 x = 2.0) at alpha_inj = 0.7,
    the kernel extrapolates log10 of the factor linearly from the last two nodes.
    """
    # Compute expected value from the npz table
    from tengri.components.radio.radio_jp_kernel import _TABLE_PATH

    data = np.load(_TABLE_PATH, allow_pickle=False)
    log10x = data["log10x"].astype(np.float64)
    alpha_inj = data["alpha_inj"].astype(np.float64)
    log10_factor = data["log10_factor"].astype(np.float64)

    # Find alpha_inj = 0.7 column index
    alpha_col = np.argmin(np.abs(alpha_inj - 0.7))
    f = log10_factor[:, alpha_col]  # factor values at alpha_inj=0.7

    # Last two factor values and their log10 x positions
    f_last = f[-1]
    f_second_last = f[-2]
    x_last = log10x[-1]
    x_second_last = log10x[-2]

    # Linear extrapolation: f(2.5) = f[-1] + (f[-1] - f[-2]) * (2.5 - x[-1]) / (x[-1] - x[-2])
    expected = 10.0 ** (
        f_last + (f_last - f_second_last) * (2.5 - x_last) / (x_last - x_second_last)
    )

    from tengri.components.radio.radio_jp_kernel import jp_kernel

    factor = jp_kernel(nu_hz=10**2.5, nu_break_hz=1.0, alpha_inj=0.7)
    assert jnp.isfinite(factor), "extrapolation above the grid is not finite"
    assert jnp.allclose(factor, expected, rtol=1e-10), f"expected {expected}, got {float(factor)}"
