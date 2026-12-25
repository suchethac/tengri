# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Dey+2024 radio SED model functions.

Tests each Dey+2024 Table 2 shape function by closed-form evaluation
from the docstring formulae, using plain numpy (NOT tengri helpers).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.radio.radio import (
    radio_c2,
    radio_c2_1sa,
    radio_c2_1san,
    radio_c2_1sanan2,
    radio_pl,
    radio_sfg_c,
    radio_sfg_nc,
    radio_sfg_nc2,
)

# float64 is a suite-wide policy: tests/conftest.py sets jax_enable_x64 once, and
# tests/contract/test_float64_is_set_once.py forbids a second module-level call.

pytestmark = pytest.mark.gradient

# ---------------------------------------------------------------------------
# Closed-form evaluations (plain numpy, from Dey+2024 docstrings / Eqs.)
# ---------------------------------------------------------------------------

FREQ_GHZ = np.logspace(-1, np.log10(20), 5)  # 0.1, 0.464, 2.15, 10, 20 GHz
NU = FREQ_GHZ * 1.0e9  # convert to Hz
WAVE = 299792458.0 / NU * 1e10  # Angstroms

PL_PARAMS = {"A": 1.0, "alpha": -0.8}
SFG_NC_PARAMS = {"A": 2.0, "alpha": -0.7, "B": 0.5}
SFG_C_PARAMS = {"A": 2.0, "alpha": -0.7, "B": 0.5, "nu_t": 1.5e9}
SFG_NC2_PARAMS = {"A": 1.5, "alpha1": -0.8, "B": 0.5, "C": 1.0, "alpha2": -0.5, "D": 0.2}
C2_PARAMS = {
    "A": 2.0,
    "alpha1": -0.8,
    "B": 0.5,
    "C": 1.0,
    "alpha2": -0.5,
    "D": 0.3,
    "nu_t1": 1.5e9,
    "nu_t2": 3.0e9,
}
C2_1SA_PARAMS = {"A": 2.0, "alpha": -0.7, "B": 0.5, "nu_t": 1.5e9}
C2_1SAN_PARAMS = {"A": 2.0, "alpha": -0.7, "B": 0.5, "C": 1.0, "nu_t": 1.5e9}
C2_1SAN2_PARAMS = {"A": 2.0, "alpha": -0.7, "B": 0.5, "C": 1.0, "D": 0.3, "nu_t": 1.5e9}


def _f_pl(nu, A, alpha, nu_ref=1.4e9):
    """Power law: S_nu = A (nu/nu_ref)^alpha"""
    return A * (nu / nu_ref) ** alpha


def _f_sfg_nc(nu, A, alpha, B, nu_ref=1.4e9):
    """SF NC: S_nu = A(nu/nu0)^alpha + B(nu/nu0)^{-0.1}"""
    return A * (nu / nu_ref) ** alpha + B * (nu / nu_ref) ** (-0.1)


def _f_sfg_c(nu, A, alpha, B, nu_t, nu_ref=1.4e9):
    """Closed-form for SFG C."""
    tau_nu = (nu / nu_t) ** (-2.1)
    return (1.0 - np.exp(-tau_nu)) * (B + A * (nu / nu_t) ** (0.1 + alpha)) * (nu / nu_t) ** 2


def _f_sfg_nc2(nu, A, alpha1, B, C, alpha2, D, nu_ref=1.4e9):
    """SF NC2: S_nu = A(nu/nu0)^a1 + B(nu/nu0)^{-0.1} + C(nu/nu0)^a2 + D(nu/nu0)^{-0.1}"""
    return (
        A * (nu / nu_ref) ** alpha1
        + B * (nu / nu_ref) ** (-0.1)
        + C * (nu / nu_ref) ** alpha2
        + D * (nu / nu_ref) ** (-0.1)
    )


def _f_c2(nu, A, alpha1, B, C, alpha2, D, nu_t1, nu_t2, nu_ref=1.4e9):
    """C2 model: two FFA + free-free terms"""
    tau1 = (nu / nu_t1) ** (-2.1)
    tau2 = (nu / nu_t2) ** (-2.1)
    comp1 = (1.0 - np.exp(-tau1)) * A * (nu / nu_t1) ** (0.1 + alpha1) * (nu / nu_t1) ** 2
    comp2 = (1.0 - np.exp(-tau2)) * C * (nu / nu_t2) ** (0.1 + alpha2) * (nu / nu_t2) ** 2
    ff1 = B * (nu / nu_ref) ** (-0.1)
    ff2 = D * (nu / nu_ref) ** (-0.1)
    return comp1 + comp2 + ff1 + ff2


def _f_c2_1sa(nu, A, alpha, B, nu_t, nu_ref=1.4e9):
    """C2 1SA: S_nu = (1-e^{-tau_nu})A(nu/nu_t)^{0.1+alpha}(nu/nu_t)^2 + B(nu/nu_ref)^{-0.1}"""
    tau_nu = (nu / nu_t) ** (-2.1)
    synch = A * (nu / nu_t) ** (0.1 + alpha) * (nu / nu_t) ** 2
    ff = B * (nu / nu_ref) ** (-0.1)
    return (1.0 - np.exp(-tau_nu)) * synch + ff


def _f_c2_1san(nu, A, alpha, B, C, nu_t, nu_ref=1.4e9):
    """Closed-form for C2 1SAN."""
    tau_nu = (nu / nu_t) ** (-2.1)
    synch_ffa = (1.0 - np.exp(-tau_nu)) * A * (nu / nu_t) ** (0.1 + alpha) * (nu / nu_t) ** 2
    ff_total = B * (nu / nu_ref) ** (-0.1) + C * (nu / nu_ref) ** (-0.1)
    return synch_ffa + ff_total


def _f_c2_1sanan2(nu, A, alpha, B, C, D, nu_t, nu_ref=1.4e9):
    """Closed-form for C2 1SAN2."""
    tau_nu = (nu / nu_t) ** (-2.1)
    synch_ffa = (1.0 - np.exp(-tau_nu)) * A * (nu / nu_t) ** (0.1 + alpha) * (nu / nu_t) ** 2
    ff_total = (
        B * (nu / nu_ref) ** (-0.1) + C * (nu / nu_ref) ** (-0.1) + D * (nu / nu_ref) ** (-0.1)
    )
    return synch_ffa + ff_total


# ---------------------------------------------------------------------------
# Test 1: Closed-form evaluation
# ---------------------------------------------------------------------------


def test_pl_closed_form():
    exact = _f_pl(NU, **PL_PARAMS)
    got = radio_pl(WAVE, **PL_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_sfg_nc_closed_form():
    exact = _f_sfg_nc(NU, **SFG_NC_PARAMS)
    got = radio_sfg_nc(WAVE, **SFG_NC_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_sfg_c_closed_form():
    exact = _f_sfg_c(NU, **SFG_C_PARAMS)
    got = radio_sfg_c(WAVE, **SFG_C_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_sfg_nc2_closed_form():
    exact = _f_sfg_nc2(NU, **SFG_NC2_PARAMS)
    got = radio_sfg_nc2(WAVE, **SFG_NC2_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_c2_closed_form():
    exact = _f_c2(NU, **C2_PARAMS)
    got = radio_c2(WAVE, **C2_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_c2_1sa_closed_form():
    exact = _f_c2_1sa(NU, **C2_1SA_PARAMS)
    got = radio_c2_1sa(WAVE, **C2_1SA_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_c2_1san_closed_form():
    exact = _f_c2_1san(NU, **C2_1SAN_PARAMS)
    got = radio_c2_1san(WAVE, **C2_1SAN_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


def test_c2_1sanan2_closed_form():
    exact = _f_c2_1sanan2(NU, **C2_1SAN2_PARAMS)
    got = radio_c2_1sanan2(WAVE, **C2_1SAN2_PARAMS)
    np.testing.assert_allclose(got, exact, rtol=1e-6)


# ---------------------------------------------------------------------------
# Test 2: Turnover
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "func, params",
    [
        (radio_c2_1sa, C2_1SA_PARAMS),
        (radio_c2_1san, C2_1SAN_PARAMS),
        (radio_c2_1sanan2, C2_1SAN2_PARAMS),
    ],
)
def test_turnover(func, params):
    """Assert turnover: spectrum peaks near nu_t where tau_nu = 1.

    The spectrum must peak near the stated nu_t (analytic expectation: for
    alpha=-0.7, peak at ~1.15*nu_t) and fall at nu << nu_t with the FFA slope.
    """
    # Disable free-free terms for pure synchrotron+FFA check
    pure_params = params.copy()
    for k in ["B", "C", "D"]:
        if k in pure_params:
            pure_params[k] = 0.0

    nu_t = pure_params["nu_t"]
    nu_fine = np.logspace(np.log10(0.1e9), np.log10(20e9), 200)
    w_fine = 299792458.0 / nu_fine * 1e10
    S_fine = func(w_fine, **pure_params)

    peak_nu = nu_fine[np.argmax(S_fine)]
    assert 0.8 * nu_t < peak_nu < 1.2 * nu_t, f"Peak {peak_nu:.2e} not near nu_t {nu_t:.2e}"

    # Low frequency slope: S_nu ~ nu^(2.1 + alpha)
    nu_low = np.logspace(np.log10(0.01e9), np.log10(0.1e9), 10)
    w_low = 299792458.0 / nu_low * 1e10
    S_low = func(w_low, **pure_params)
    slope_low = np.polyfit(np.log10(nu_low), np.log10(S_low), 1)[0]
    # For alpha=-0.7, slope should be ~1.4
    assert slope_low > 0.5, f"Low-frequency slope {slope_low:.2f} unexpectedly negative"


# ---------------------------------------------------------------------------
# Test 3: Gradients
# ---------------------------------------------------------------------------


def _central_fd(f, x, eps=None):
    """Central finite difference with a relative step eps = 1e-6 * |x|.

    A relative step keeps the truncation/roundoff trade-off sane for parameters
    of very different magnitude (e.g. A ~ 1 vs nu_t ~ 1.5e9 Hz).
    """
    if eps is None:
        eps = 1e-6 * abs(x)
    return (f(x + eps) - f(x - eps)) / (2.0 * eps)


@pytest.mark.parametrize(
    "func, params, param_name",
    [
        # Linear-in-A rows.
        (radio_pl, PL_PARAMS, "A"),
        (radio_sfg_nc, SFG_NC_PARAMS, "A"),
        (radio_sfg_c, SFG_C_PARAMS, "A"),
        (radio_sfg_nc2, SFG_NC2_PARAMS, "A"),
        (radio_c2, C2_PARAMS, "A"),
        (radio_c2_1sa, C2_1SA_PARAMS, "A"),
        (radio_c2_1san, C2_1SAN_PARAMS, "A"),
        (radio_c2_1sanan2, C2_1SAN2_PARAMS, "A"),
        # Nonlinear spectral-index rows.
        (radio_pl, PL_PARAMS, "alpha"),
        (radio_sfg_nc, SFG_NC_PARAMS, "alpha"),
        (radio_sfg_c, SFG_C_PARAMS, "alpha"),
        (radio_c2_1sa, C2_1SA_PARAMS, "alpha"),
        (radio_c2_1san, C2_1SAN_PARAMS, "alpha"),
        (radio_c2_1sanan2, C2_1SAN2_PARAMS, "alpha"),
        (radio_sfg_nc2, SFG_NC2_PARAMS, "alpha1"),
        (radio_sfg_nc2, SFG_NC2_PARAMS, "alpha2"),
        # Turnover-frequency rows.
        (radio_sfg_c, SFG_C_PARAMS, "nu_t"),
        (radio_c2_1sa, C2_1SA_PARAMS, "nu_t"),
        (radio_c2_1san, C2_1SAN_PARAMS, "nu_t"),
        (radio_c2_1sanan2, C2_1SAN2_PARAMS, "nu_t"),
    ],
)
def test_grad(func, params, param_name):
    """jax.grad w.r.t. a (possibly nonlinear) parameter is finite, non-zero,
    and matches a central finite difference.
    """
    val = params[param_name]

    def f_wrapped(p_val):
        p = params.copy()
        p[param_name] = p_val
        return jnp.sum(func(WAVE, **p))

    grad_jax = jax.grad(f_wrapped)(val)
    grad_fd = _central_fd(lambda p: jnp.sum(func(WAVE, **{**params, param_name: p})), val)

    assert np.isfinite(float(grad_jax))
    # A parameter can carry a large value (nu_t ~ 1.5e9 Hz) whose absolute
    # gradient is tiny in SI units; the meaningful check is that it is not
    # exactly zero. Multiplication by the (non-zero) parameter value does not
    # change zero-ness, so this is equivalent to a relative-gradient check.
    assert float(grad_jax) != 0.0, f"zero jax gradient for {param_name} in {func.__name__}"
    np.testing.assert_allclose(grad_jax, grad_fd, rtol=1e-4)
