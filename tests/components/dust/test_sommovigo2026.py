# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the Sommovigo+2026 symbolic-regression attenuation law.

Data cross-validation is impossible here: the paper publishes no tabulated
curves and there is no data release (verified against the spawner in the
LaTeX source), so this module only checks the published equation, the paper's
own parameter properties, and the behavior of the declared free priors.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust._params import ATTENUATION_PARAMS
from tengri.components.dust.attenuation import sommovigo2026

pytestmark = pytest.mark.contract

# Paper's equation constants (Eq. 7)
_C0 = 0.4002
_C1 = 285.6
_C2 = 0.2092
_C3 = 9.223
_C4 = 1.016
_LAMBDA_V_UM = 0.5542  # lambda_V = 5542 A = 0.5542 um


def _declared_box(names: list[str]) -> list[tuple[float, float]]:
    """Read the declared free-prior [lo, hi] box for the given parameter names."""
    decls = {d.name: d for d in ATTENUATION_PARAMS}
    box = []
    for n in names:
        decl = decls[n]
        assert decl.free_prior is not None, f"{n} has no declared free_prior"
        box.append((float(decl.free_prior.lo), float(decl.free_prior.hi)))
    return box


def _law_without_bump(wavelength, B1s, B2s, B3):
    """Eq. 7 with the Drude bump term structurally removed (term1 omitted)."""
    wave_um = wavelength / 1e4
    x = wave_um / _LAMBDA_V_UM
    term2 = (B1s * 1e3 + B2s * 1e3 * (x - _C2)) * (x - _C2) * (jnp.exp(-_C3 * x) - jnp.exp(-_C3))
    term3 = jnp.exp(B3 * (jnp.tanh(_C4) - jnp.tanh(_C4 * x)))
    a = term2 + term3
    x_5500 = 5500.0 / 5542.0
    t2_5500 = (
        (B1s * 1e3 + B2s * 1e3 * (x_5500 - _C2))
        * (x_5500 - _C2)
        * (jnp.exp(-_C3 * x_5500) - jnp.exp(-_C3))
    )
    t3_5500 = jnp.exp(B3 * (jnp.tanh(_C4) - jnp.tanh(_C4 * x_5500)))
    a_5500 = t2_5500 + t3_5500
    return jnp.maximum(a / a_5500, 0.0)


def _paper_eq(wavelength, B0, B1s, B2s, B3):
    """Direct reimplementation of Eq. 7 from Sommovigo+2026."""
    wave_um = wavelength / 1e4
    x = wave_um / _LAMBDA_V_UM

    term1 = jnp.exp(-_C1 * (x - _C0) ** 2) - jnp.exp(-_C1 * (1 - _C0) ** 2)
    term2 = (B1s * 1e3 + B2s * 1e3 * (x - _C2)) * (x - _C2) * (jnp.exp(-_C3 * x) - jnp.exp(-_C3))
    term3 = jnp.exp(B3 * (jnp.tanh(_C4) - jnp.tanh(_C4 * x)))
    a = B0 * term1 + term2 + term3

    x_5500 = 5500.0 / 5542.0
    t1_5500 = jnp.exp(-_C1 * (x_5500 - _C0) ** 2) - jnp.exp(-_C1 * (1 - _C0) ** 2)
    t2_5500 = (
        (B1s * 1e3 + B2s * 1e3 * (x_5500 - _C2))
        * (x_5500 - _C2)
        * (jnp.exp(-_C3 * x_5500) - jnp.exp(-_C3))
    )
    t3_5500 = jnp.exp(B3 * (jnp.tanh(_C4) - jnp.tanh(_C4 * x_5500)))
    a_5500 = B0 * t1_5500 + t2_5500 + t3_5500

    return jnp.maximum(a / a_5500, 0.0)


def test_sommovigo2026_normalization():
    """The law must be normalized to k(5500 A) = 1 for any parameters."""
    wavelength = jnp.array([5500.0])

    # Test with default parameters
    k_def = sommovigo2026(wavelength)
    np.testing.assert_allclose(k_def, 1.0, atol=1e-6)

    # Test with random parameters
    params = [
        {"dust_B0": 0.5, "dust_B1s": -0.1, "dust_B2s": 1.0, "dust_B3": 2.0},
        {"dust_B0": 3.0, "dust_B1s": 0.05, "dust_B2s": 0.5, "dust_B3": 4.0},
        {"dust_B0": 0.0, "dust_B1s": -0.2, "dust_B2s": 2.0, "dust_B3": 1.0},
    ]
    for p in params:
        k = sommovigo2026(wavelength, **p)
        np.testing.assert_allclose(k, 1.0, atol=1e-6)


def test_sommovigo2026_bump_behavior():
    """Test that the bump peak is at c0*5542 = 2217.9 A and scales linearly with B0.

    Test the bump the right way: on a fine grid (<=1 A steps over 1900-2600 A)
    take k(B0) - k(B0=0) at fixed B1s,B2s,B3, and assert its peak is at
    c0*5542 = 2217.9 A within 2 A, and its amplitude scales linearly with B0.
    """
    # Central wavelength lambda_V = 5542 A.
    # Bump center c0 = 0.4002 -> lambda_peak = 0.4002 * 5542 = 2217.9 A

    # Fixed parameters (per paper's Fig. 5 central values)
    B1s = -0.074  # rescaled FUV slope
    B2s = 0.782  # rescaled UV->optical curvature
    B3 = 3.28  # large-scale UV-to-optical slope

    # Fine wavelength grid with <=1 A steps over 1900-2600 A
    wavelengths = jnp.arange(1900.0, 2600.1, 1.0)

    # Test with B0 = 0 (bump-free)
    k_no_bump = sommovigo2026(wavelengths, dust_B0=0.0, dust_B1s=B1s, dust_B2s=B2s, dust_B3=B3)

    # Test with B0 = 2.0 (bump on)
    k_with_bump = sommovigo2026(wavelengths, dust_B0=2.0, dust_B1s=B1s, dust_B2s=B2s, dust_B3=B3)

    # Compute the bump: difference between B0=2.0 and B0=0.0
    bump = k_with_bump - k_no_bump

    # The bump should peak at c0*5542 = 2217.9 A
    peak_idx = jnp.argmax(bump)
    peak_wl = wavelengths[peak_idx]
    assert 2215.9 < peak_wl < 2221.9, (
        f"Bump peak at {peak_wl:.1f} A, expected ~2217.9 A within 2 A"
    )

    # Amplitude should scale linearly with B0
    # Compare B0=2.0 vs B0=1.0
    k_b0_1 = sommovigo2026(wavelengths, dust_B0=1.0, dust_B1s=B1s, dust_B2s=B2s, dust_B3=B3)
    bump_1 = k_b0_1 - k_no_bump

    # The peak of the B0=1.0 bump should be approximately half of B0=2.0 bump
    bump_2_peak = float(jnp.max(bump))
    bump_1_peak = float(jnp.max(bump_1))

    # Amplitude should scale linearly: bump_2_peak ≈ 2 * bump_1_peak
    # Allow 10% tolerance for numerical reasons
    assert abs(bump_2_peak - 2.0 * bump_1_peak) / bump_1_peak < 0.1, (
        f"Bump amplitude not linear: B0=2.0 peak={bump_2_peak:.4f}, "
        f"2*B0=1.0 peak={2.0 * bump_1_peak:.4f}"
    )


def test_sommovigo2026_implements_equation():
    """Verify that the implementation matches the published equation (Eq. 7).

    This test reimplements the equation in the test itself to ensure that the
    production code matches the formula as written in the paper.
    """
    # Wavelength grid inside the paper's fitted domain (below 1 micron, where the
    # jnp.maximum(k, 0) floor does not engage)
    wavelengths = jnp.array([912.0, 1200.0, 1500.0, 1800.0, 2000.0, 2175.0, 2500.0, 5500.0])

    # Parameter sets
    params = [
        (1.86, -0.074, 0.782, 3.28),
        (1.0, 0.0, 1.0, 2.0),
    ]

    for p in params:
        k_paper = _paper_eq(wavelengths, *p)
        k_impl = sommovigo2026(
            wavelengths,
            dust_B0=p[0],
            dust_B1s=p[1],
            dust_B2s=p[2],
            dust_B3=p[3],
        )
        np.testing.assert_allclose(k_impl, k_paper, rtol=1e-12, atol=0)


def test_sommovigo2026_bump_vanishes_with_b0_zero():
    """The paper's own property: with B0 = 0 the Drude bump term vanishes
    exactly, so the curve equals the same law with the Drude term removed
    (rtol 1e-12)."""
    wavelength = jnp.linspace(912.0, 30000.0, 400)
    B1s, B2s, B3 = -0.074, 0.782, 3.28

    k_b0_zero = sommovigo2026(wavelength, dust_B0=0.0, dust_B1s=B1s, dust_B2s=B2s, dust_B3=B3)
    k_no_bump_term = _law_without_bump(wavelength, B1s, B2s, B3)

    np.testing.assert_allclose(k_b0_zero, k_no_bump_term, rtol=1e-12, atol=0)


def test_sommovigo2026_gradients():
    """Verify that all four parameters have non-zero gradients."""
    wavelength = jnp.array([1500.0, 2175.0, 5500.0, 10000.0])

    def objective(p):
        return jnp.sum(
            sommovigo2026(wavelength, dust_B0=p[0], dust_B1s=p[1], dust_B2s=p[2], dust_B3=p[3])
        )

    p_val = jnp.array([1.86, -0.074, 0.782, 3.28])
    grads = jax.grad(objective)(p_val)

    assert jnp.all(jnp.isfinite(grads))
    assert jnp.all(jnp.abs(grads) > 1e-5), f"Gradients too small: {grads}"


def test_sommovigo2026_prior_corners_finite_non_negative():
    """At all 2^n corners of the declared free-prior box (B0, B1s, B2s, B3),
    the curve is finite and >= 0 over 912-30000 A."""
    names = ["dust_B0", "dust_B1s", "dust_B2s", "dust_B3"]
    box = _declared_box(names)
    wavelengths = jnp.linspace(912.0, 30000.0, 400)

    for corner in itertools.product(*box):
        kwargs = dict(zip(names, corner))
        k = sommovigo2026(wavelengths, **kwargs)
        assert jnp.all(jnp.isfinite(k)), f"non-finite k for {kwargs}"
        assert jnp.all(k >= 0.0), f"negative k for {kwargs}: min k = {float(jnp.min(k))}"
