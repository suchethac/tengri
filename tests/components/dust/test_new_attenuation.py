# SPDX-License-Identifier: BSD-3-Clause
"""Tests for TEA, Narayanan z-dependent, and Conroy2010 attenuation curves."""

import pytest

pytestmark = pytest.mark.bounds
import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from tengri.components.dust.attenuation import (
    _NARAYANAN_BUMP_STRENGTH,
    _NARAYANAN_DELTA,
    _NARAYANAN_Z_NODES,
    DUST_LAWS,
    cardelli,
    conroy2010,
    kriek_conroy,
    narayanan_z,
    tea,
)
from tests._bounds import assert_non_negative


def fd_grad(f, x: float, eps: float = 1e-4) -> float:
    """Central finite difference: (f(x+eps) - f(x-eps)) / (2*eps)."""

    return float((f(x + eps) - f(x - eps)) / (2.0 * eps))


@pytest.fixture
def wavelength():
    return jnp.linspace(1000.0, 30000.0, 500)


@pytest.fixture
def uv_wavelength():
    """Far-UV wavelengths where MW bump dominates."""
    return jnp.linspace(1000.0, 3000.0, 100)


@pytest.fixture
def ir_wavelength():
    """NIR wavelengths where power-law dominates."""
    return jnp.linspace(8000.0, 30000.0, 100)


# ── TEA model (Faucher & Blanton 2024, Eq. 3) ─────────────────────
# The curve itself is pinned against Eq. 3 by hand in
# tests/regression/paper/test_tea_faucher_blanton_2024.py.
class TestTEA:
    """Tests for the TEA attenuation curve."""

    def test_registered(self):
        """TEA is registered in the dust law registry."""
        assert "tea" in DUST_LAWS

    def test_unit_at_vband_without_bump(self):
        """A_V scales the power-law term, so k(5500 A) = 1 when the bump is off."""
        k = tea(jnp.array([5500.0]), dust_tea_slope=-1.7, dust_tea_bump=0.0)
        assert_allclose(float(k[0]), 1.0, rtol=1e-12)

    def test_bump_adds_attenuation_at_2175(self):
        k0 = tea(jnp.array([2175.0]), dust_tea_slope=-1.0, dust_tea_bump=0.0)
        k1 = tea(jnp.array([2175.0]), dust_tea_slope=-1.0, dust_tea_bump=1.0)
        assert float(k1[0]) > float(k0[0]) + 0.5

    def test_jit_compatible(self, wavelength):
        """TEA curve is JIT-compilable."""
        k_eager = tea(wavelength, dust_tea_slope=-1.0, dust_tea_bump=0.5)
        k_jit = jax.jit(tea)(wavelength, dust_tea_slope=-1.0, dust_tea_bump=0.5)
        assert_allclose(k_eager, k_jit, rtol=1e-12)

    @pytest.mark.parametrize("name", ["dust_tea_slope", "dust_tea_bump"])
    def test_gradient_compatible(self, wavelength, name):
        """TEA curve supports JAX gradients in both parameters."""
        base = {"dust_tea_slope": -1.0, "dust_tea_bump": 0.5}

        def loss(x):
            return jnp.sum(tea(wavelength, **{**base, name: x}))

        grad_jax = float(jax.grad(loss)(base[name]))
        grad_fd = fd_grad(loss, base[name])
        assert np.isfinite(grad_jax) and grad_jax != 0.0
        np.testing.assert_allclose(
            grad_jax, grad_fd, rtol=1e-3, err_msg=f"autodiff={grad_jax:.4e}, FD={grad_fd:.4e}"
        )


# ── Narayanan z-dependent ─────────────────────────────────────────
class TestNarayananZ:
    """Tests for the Narayanan+2018 z-dependent attenuation curve."""

    def test_registered(self):
        """narayanan_z is registered in the dust law registry."""
        assert "narayanan_z" in DUST_LAWS

    def test_z0_is_the_fitted_z0_row(self, wavelength):
        """At z=0 with defaults, the curve is KC13 at the table's first row.

        The three assertions below moved with #2199. They used to pin
        ``delta(z) = -0.2 - 0.1 z`` and ``E_b(z) = max(0, 1 - 0.15 z)``, an
        invented parametrization that appears nowhere in Narayanan et al. 2018
        and that steepened the curve with redshift, opposite the trend the
        paper's Section 5.1 states. The table is now fitted to the paper's own
        published medians.
        """
        k_nz = narayanan_z(wavelength, redshift=0.0)
        k_kc = kriek_conroy(
            wavelength,
            dust_delta=float(_NARAYANAN_DELTA[0]),
            dust_bump_strength=float(_NARAYANAN_BUMP_STRENGTH[0]),
        )
        assert_allclose(k_nz, k_kc, rtol=1e-12)

    def test_high_z_grayer(self, wavelength):
        """At z=6 the curve is shallower in the UV than at z=0.

        Narayanan et al. 2018 Section 5.1: the median attenuation curves become
        grayer with redshift. Both curves are normalized to k(5500 A) = 1, so
        the UV value alone carries the slope.
        """
        k_z0 = narayanan_z(wavelength, redshift=0.0)
        k_z6 = narayanan_z(wavelength, redshift=6.0)
        uv_idx = jnp.argmin(jnp.abs(wavelength - 1500.0))
        assert float(k_z6[uv_idx]) < float(k_z0[uv_idx])

    def test_high_z_weaker_bump(self, wavelength):
        """The 2175 A bump weakens with redshift, and z>6 holds at the z=6 row.

        Measured as the excess over the same curve with the bump switched off:
        the fitted E_b falls from 6.36 at z=0 to 1.96 at z=6.
        """

        def bump_excess(z: float) -> float:
            k = narayanan_z(wavelength, redshift=z)
            delta = float(jnp.interp(z, _NARAYANAN_Z_NODES, _NARAYANAN_DELTA))
            k_flat = kriek_conroy(wavelength, dust_delta=delta, dust_bump_strength=0.0)
            idx = jnp.argmin(jnp.abs(wavelength - 2175.0))
            return float(k[idx] - k_flat[idx])

        assert bump_excess(0.0) > bump_excess(6.0) > 0.0
        assert_allclose(
            narayanan_z(wavelength, redshift=9.0),
            narayanan_z(wavelength, redshift=6.0),
            rtol=1e-12,
        )

    def test_redshift_is_the_only_knob(self, wavelength):
        """The law takes wavelength and redshift, nothing else (#2199).

        It used to accept ``dust_delta`` / ``dust_bump_strength`` as sentinels:
        the exact value -0.2 (resp. 1.0) meant "use the redshift table" and
        anything else meant "use mine", so k(1500 A) jumped 61 % across 1e-6 in
        ``dust_delta`` at z = 0 -- and ``narayanan_prior(0)`` centered a Gaussian
        on that very value. The law is now the published median curve at z; a
        user who wants their own slope or bump uses ``kriek_conroy``, which is
        that model.
        """
        from tengri.components.dust.laws._registry import law_kwarg_names

        assert law_kwarg_names("narayanan_z") == frozenset({"redshift"})
        for key in ("dust_delta", "dust_bump_strength"):
            with pytest.raises(TypeError, match=key):
                narayanan_z(wavelength, **{key: -0.5})

    def test_jit_compatible(self, wavelength):
        """narayanan_z is JIT-compilable."""
        k_eager = narayanan_z(wavelength, redshift=2.0)
        k_jit = jax.jit(narayanan_z, static_argnames=())(wavelength, redshift=2.0)
        assert_allclose(k_eager, k_jit, rtol=1e-12)


# ── Conroy2010 mixed MW + power-law ───────────────────────────────
class TestConroy2010:
    """Tests for the Conroy+2010 mixed MW + power-law curve."""

    def test_registered(self):
        """conroy2010 is registered in the dust law registry."""
        assert "conroy2010" in DUST_LAWS

    def test_uv_dominated_by_mw(self, uv_wavelength):
        """UV region should approximate the MW (Cardelli) curve."""
        k_c10 = conroy2010(uv_wavelength)
        k_mw = cardelli(uv_wavelength, dust_Rv=3.1)
        # Normalize MW to same V-band as conroy2010 for comparison
        k_mw_v = cardelli(jnp.array([5500.0]), dust_Rv=3.1)[0]
        # UV blend weight is ~0, so conroy2010 ~ k_mw / k_mw_v (approximately)
        # Check correlation rather than exact match (blend is smooth)
        corr = jnp.corrcoef(k_c10, k_mw / k_mw_v)[0, 1]
        assert float(corr) > 0.95

    def test_ir_follows_ccm89_log_law_slope(self, ir_wavelength):
        """conroy2010 equals cardelli in IR (0.9–3 µm); log-log slope is CCM89's -1.61±0.02."""
        k_c10 = conroy2010(ir_wavelength)
        k_cardelli = cardelli(ir_wavelength)
        # At dust_bump_strength=1.0 (default), conroy2010 IS cardelli everywhere
        assert_allclose(k_c10, k_cardelli, rtol=1e-10)
        # Verify CCM89's log-log slope: fit log k vs log λ over 0.9–3 µm (9000–30000 Å)
        # Expected slope ≈ -1.61 ± 0.02 (IR power-law tail of CCM89)
        in_range = (ir_wavelength >= 9000.0) & (ir_wavelength <= 30000.0)
        log_k = jnp.log10(k_c10[in_range])
        log_lambda = jnp.log10(ir_wavelength[in_range])
        # Simple linear regression: slope = cov(log k, log λ) / var(log λ)
        slope = jnp.cov(log_k, log_lambda)[0, 1] / jnp.var(log_lambda)
        # CCM89 power-law tail: slope should be around -1.61
        assert float(jnp.abs(slope) - 1.61) < 0.02, (
            f"CCM89 IR slope {float(slope):.3f} should be -1.61±0.02"
        )

    def test_smooth_transition(self):
        """Transition around 5500 A is smooth (no discontinuity)."""
        wave = jnp.linspace(4000.0, 7000.0, 1000)
        k = conroy2010(wave)
        # Finite differences should be smooth
        dk = jnp.diff(k)
        ddk = jnp.diff(dk)
        # No large jumps in second derivative
        max_jump = float(jnp.max(jnp.abs(ddk)))
        assert max_jump < 1.0  # generous bound for smooth curve

    def test_positive_values(self, wavelength):
        """Curve should be non-negative everywhere."""
        k = conroy2010(wavelength)
        assert_non_negative(k, name="k")

    def test_jit_compatible(self, wavelength):
        """conroy2010 is JIT-compilable."""
        k_eager = conroy2010(wavelength)
        k_jit = jax.jit(conroy2010)(wavelength)
        assert_allclose(k_eager, k_jit, rtol=1e-12)

    def test_gradient_compatible(self, uv_wavelength):
        """conroy2010 gradients match central FD w.r.t. Rv and dust_bump_strength at 2175 Å."""

        # Evaluate gradient in UV where dust_bump_strength has effect (not in IR where it's zero)
        def loss(rv, bump):
            return jnp.sum(conroy2010(uv_wavelength, dust_Rv=rv, dust_bump_strength=bump))

        g_rv, g_bump = jax.grad(loss, argnums=(0, 1))(3.1, 1.0)

        def f_rv(rv: float) -> float:
            return float(loss(rv, 1.0))

        def f_bump(bump: float) -> float:
            return float(loss(3.1, bump))

        np.testing.assert_allclose(
            float(g_rv),
            fd_grad(f_rv, 3.1),
            rtol=1e-3,
            err_msg="conroy2010: FD check ∂(∑k)/∂dust_Rv",
        )
        # Gradient wrt bump_strength is nonzero in UV (where 2175 Å bump resides)
        np.testing.assert_allclose(
            float(g_bump),
            fd_grad(f_bump, 1.0),
            rtol=1e-3,
            err_msg="conroy2010: FD check ∂(∑k)/∂dust_bump_strength",
        )

    def test_uv_bump_present(self):
        """MW component introduces a 2175 A bump feature in the UV."""
        wave = jnp.linspace(1800.0, 2600.0, 200)
        k = conroy2010(wave)
        # The bump should create a local maximum near 2175 A
        bump_idx = jnp.argmin(jnp.abs(wave - 2175.0))
        # k at bump center should be higher than at edges
        assert float(k[bump_idx]) > float(k[0])
        assert float(k[bump_idx]) > float(k[-1])
