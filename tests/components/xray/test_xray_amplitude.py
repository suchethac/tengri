# SPDX-License-Identifier: BSD-3-Clause
"""Physical-amplitude tests for X-ray AGN corona component.

Tests pin alpha_ox and powerlaw slopes against literature values to catch
silent regressions in the corona model.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.conservation


class TestXrayAgnCorona:
    def test_amplitude_at_2_keV(self):
        """L_bol=10^44 erg/s ⇒ L_ν(2 keV) ≈ 3.6e24 erg/s/Hz.

        From alpha_ox = -1.4, L_2500 = L_bol / (BC * nu_2500),
        L_2keV = L_2500 * 10^(alpha_ox/0.384).
        """
        # PR #329 changed xray_agn_corona's signature to take L_2500_30deg
        # directly (matching X-CIGALE yang20.py). The legacy L_bol-driven path
        # is the private _xray_agn_corona_bolometric (the public name was removed), which is
        # what these physics-pinning tests target.
        from tengri.components.xray.xray import _xray_agn_corona_bolometric as xray_agn_corona

        wl = jnp.array([6.2])
        L = float(np.array(xray_agn_corona(wl, L_agn_bol=1e44))[0])
        assert 1e24 < L < 1e25, f"L_nu(2 keV) = {L:.2e}"

    def test_powerlaw_slope_gamma_1p8(self):
        """Gamma=1.8 ⇒ F_nu ∝ nu^(1-Gamma) ⇒ L(10)/L(1) ≈ 10^(-0.8) ≈ 0.158."""
        # PR #329 changed xray_agn_corona's signature to take L_2500_30deg
        # directly (matching X-CIGALE yang20.py). The legacy L_bol-driven path
        # is the private _xray_agn_corona_bolometric (the public name was removed), which is
        # what these physics-pinning tests target.
        from tengri.components.xray.xray import _xray_agn_corona_bolometric as xray_agn_corona

        wl = jnp.array([12.4, 1.24])  # 1 keV, 10 keV
        L = np.array(xray_agn_corona(wl, L_agn_bol=1e44, gamma=1.8))
        ratio = L[1] / L[0]
        assert 0.12 < ratio < 0.25, f"10/1 keV ratio = {ratio:.3f}"

    def test_linearity_in_Lbol(self):
        # PR #329 changed xray_agn_corona's signature to take L_2500_30deg
        # directly (matching X-CIGALE yang20.py). The legacy L_bol-driven path
        # is the private _xray_agn_corona_bolometric (the public name was removed), which is
        # what these physics-pinning tests target.
        from tengri.components.xray.xray import _xray_agn_corona_bolometric as xray_agn_corona

        wl = jnp.array([6.2])
        a = float(np.array(xray_agn_corona(wl, L_agn_bol=1e44))[0])
        b = float(np.array(xray_agn_corona(wl, L_agn_bol=2e44))[0])
        assert abs(b / a - 2.0) < 0.01


class TestCutoffPowerlawBandNormFloat32:
    """The band integral is a divisor, so it must stay positive in pure float32."""

    def test_underflowing_spectrum_floor_is_positive_in_float32(self):
        import jax

        from tengri.components.xray.xray import _cutoff_powerlaw_band_norm

        with jax.enable_x64(False):
            band = _cutoff_powerlaw_band_norm(1.8, 1e-3, 1.0, 2.0, 10.0)
            assert band.dtype == jnp.float32
            assert float(band) > 0.0
            assert np.isfinite(float(jnp.log10(band)))
