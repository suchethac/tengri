# SPDX-License-Identifier: BSD-3-Clause
"""Regression test for ADAF T_e m_dot dependence bug.

Bug: disc.py:783-789 — T_e = 5e9 * delta^0.5 ignored m_dot.
Mahadevan 1997 Eq. 4-9: T_e ∝ (delta/m_dot)^0.5.
"""

import jax.numpy as jnp
import pytest

from tengri.components.agn.adaf import _adaf_nu_peak, adaf_spectrum

pytestmark = pytest.mark.regression_bug

_WAVE = jnp.logspace(2.5, 8.0, 500)  # 316 A to 10 cm, broad grid


class TestADAFMdotDependence:
    """Bug: disc.py:783-789 — T_e = 5e9 * delta^0.5 ignored m_dot."""

    def test_adaf_seds_differ_with_mdot(self):
        """ADAF at different L_bol (=> different derived mdot, Eq. 49) should give
        different SED shapes (T_e and synchrotron peak move). #898: mdot is derived
        from agn_log_lbol, not the retired agn_log_ledd.
        """
        l_nu_high = adaf_spectrum(_WAVE, agn_log_lbol=10.0, agn_lum_ratio=0.1, agn_log_mbh=8.0)
        l_nu_low = adaf_spectrum(_WAVE, agn_log_lbol=9.0, agn_lum_ratio=0.1, agn_log_mbh=8.0)
        # SEDs should differ in shape (not just scale, since both are renormalized to L_bol)
        ratio = l_nu_high / jnp.maximum(l_nu_low, 1e-300)
        # Synchrotron peak moves with m_dot, so the ratio should not be flat
        finite_ratio = ratio[jnp.isfinite(ratio) & (ratio > 0)]
        ratio_spread = jnp.std(jnp.log10(finite_ratio))
        assert ratio_spread > 0.01, "ADAF SED shape does not change with m_dot"

    def test_adaf_synchrotron_peak_moves_with_mdot(self):
        """A brighter faint ADAF peaks at a shorter synchrotron wavelength.

        The accretion rate follows ``agn_log_lbol``, and the electron temperature is solved
        with it, so this is the direction of the whole spectrum at low luminosity; the scaling
        with the accretion rate alone is the test below. The grid holds both peaks
        (about 7e5 and 1.4e6 A).
        """
        wave = jnp.logspace(4, 8, 2000)
        l_nu_high, l_nu_low = (
            adaf_spectrum(wave, agn_log_lbol=log_lbol, agn_lum_ratio=1.0, agn_log_mbh=8.0)
            for log_lbol in (8.0, 7.0)
        )
        peak_high = float(wave[jnp.argmax(l_nu_high)])
        peak_low = float(wave[jnp.argmax(l_nu_low)])
        # Shorter peak wavelength for the brighter one, both inside the grid
        assert wave[0] < peak_high < 0.8 * peak_low < peak_low < wave[-1], (
            f"The brighter ADAF should have the shorter peak wavelength: "
            f"high={peak_high:.2e}, low={peak_low:.2e}"
        )

    def test_synchrotron_peak_scales_as_root_mdot(self):
        """nu_p ∝ m_dot^(1/2) m^(-1/2) at fixed T_e and x_M (Mahadevan 1997 Eqs. 21-22)."""

        def nu_peak(mdot, m):
            return float(_adaf_nu_peak(t_e=5e9, x_m=300.0, m=m, mdot=mdot, alpha=0.3, beta=0.5))

        reference = nu_peak(1e-4, 1e8)
        assert nu_peak(4e-4, 1e8) == pytest.approx(2.0 * reference, rel=1e-10)
        assert nu_peak(1e-4, 4e8) == pytest.approx(0.5 * reference, rel=1e-10)
