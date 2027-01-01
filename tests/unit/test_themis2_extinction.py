# SPDX-License-Identifier: BSD-3-Clause
"""Parity tests for the THEMIS 2.0 (Y24) and THEMIS (J13) grain extinction curves.

The curves are the registered ``y24_mwrv31`` and ``j13_mwrv31`` dust laws, which
wrap ``dust_extinction.grain_models.Y24("MWRV31")`` and
``J13("MWRV31")`` (the THEMIS 2.0 EXT_2.RES table, Ysard et al. 2024, A&A 684,
A34, and the original THEMIS grain model, Jones et al. 2013, A&A 558, A62).

Parity is against the published EXT_2.RES table (read from the
``dust_extinction`` package data file) plus the continuum-relative 2175 Å bump
and the curve-implied R_V.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from tests._dust_laws import requires_dust_extinction

from tengri.components.dust.attenuation import resolve_dust_law

pytestmark = [pytest.mark.contract, requires_dust_extinction]

#: Published THEMIS 2.0 MW R_V=3.1 value (Ysard et al. 2024, A&A 684, A34).
_PUBLISHED_RV = 3.08
#: Tolerance on the curve-implied R_V.
_RV_TOLERANCE = 0.15
#: Rows of the published THEMIS 2.0 EXT_2.RES table (Ysard et al. 2024), as shipped in
#: dust_extinction's THEMIS_2.0_EXT_2.RES.txt: (file line, wavelength [µm], column 8 =
#: EXT(Total) [1e-21 cm^2/H]). Quoted verbatim so the test does not depend on the
#: package's own loader.
_EXT2_ROWS = (
    (65, 9.960900e-02, 1.888413e00),
    (90, 1.496900e-01, 1.020847e00),
    (113, 2.177400e-01, 1.096144e00),
    (156, 4.387200e-01, 3.944752e-01),
    (220, 1.244600e00, 9.439806e-02),
    (255, 2.201300e00, 3.235300e-02),
)
#: The two rows bracketing 5500 Å (file lines 169 and 170), for k(5500 Å) = 1.
_EXT2_V_BRACKET = ((5.422200e-01, 3.017647e-01), (5.511200e-01, 2.959004e-01))


def _assert_continuum_relative_bump(law):
    """Assert k(2175 Å) exceeds its continuum line by at least 10% of the line.

    The continuum is the straight line in 1/lambda between k(1700 Å) and
    k(2700 Å). A bump-free monotone curve lies on that line and fails the check.
    """
    waves = jnp.array([1700.0, 2175.0, 2700.0])
    k = np.asarray(law(waves))
    x = 1.0 / waves
    line = float(k[0] + (k[2] - k[0]) * (x[1] - x[0]) / (x[2] - x[0]))
    k_2175 = float(k[1])
    print(f"2175 Å bump: k(2175 Å)={k_2175:.4f}, continuum line={line:.4f}")
    assert k_2175 >= 1.1 * line, (
        f"k(2175 Å) = {k_2175:.4f} does not exceed the straight line in 1/λ "
        f"between k(1700 Å) = {k[0]:.4f} and k(2700 Å) = {k[2]:.4f} "
        f"(line = {line:.4f}) by at least 10% of the line value"
    )


def _assert_rv_from_curve(law, published_rv=_PUBLISHED_RV):
    """Assert the curve implies the published R_V within tolerance.

    R_V = A_V / E(B - V) = 1 / (k(4400 Å) / k(5500 Å) - 1), with B at 4400 Å
    and V at 5500 Å.
    """
    k = np.asarray(law(jnp.array([4400.0, 5500.0])))
    rv = 1.0 / (k[0] / k[1] - 1.0)
    print(f"R_V from curve: {float(rv):.4f} (published {published_rv}, tolerance {_RV_TOLERANCE})")
    assert abs(float(rv) - published_rv) <= _RV_TOLERANCE, (
        f"R_V measured from the curve = {float(rv):.4f}, expected {published_rv} ± {_RV_TOLERANCE}"
    )


class TestThemis2Extinction:
    """Tests for y24_mwrv31 and j13_mwrv31 dust laws."""

    def test_y24_mwrv31_exists(self):
        """y24_mwrv31 law is registered and callable."""
        law = resolve_dust_law("y24_mwrv31")
        assert law is not None

    def test_j13_mwrv31_exists(self):
        """j13_mwrv31 law is registered and callable."""
        law = resolve_dust_law("j13_mwrv31")
        assert law is not None

    def test_y24_mwrv31_normalization(self):
        """y24_mwrv31 is normalized to k(5500 Å) = 1."""
        law = resolve_dust_law("y24_mwrv31")
        k = law(jnp.array([5500.0]))
        assert jnp.abs(k[0] - 1.0) < 1e-6

    def test_j13_mwrv31_normalization(self):
        """j13_mwrv31 is normalized to k(5500 Å) = 1."""
        law = resolve_dust_law("j13_mwrv31")
        k = law(jnp.array([5500.0]))
        assert jnp.abs(k[0] - 1.0) < 1e-6

    def test_y24_mwrv31_parity_against_dust_extinction(self):
        """y24_mwrv31 matches dust_extinction.Y24("MWRV31") at 30+ wavelengths.

        Parity against the published EXT_2.RES table via the dust_extinction
        package (Ysard et al. 2024, A&A 684, A34). The tolerance rtol=1e-4
        accounts for interpolation error in the precomputed curve.

        Wavelengths span the full valid range [406.57 Å, 1e9 Å] with log-spacing.
        """
        from dust_extinction.grain_models import Y24

        law = resolve_dust_law("y24_mwrv31")

        # Reference curve from dust_extinction (reads THEMIS_2.0_EXT_2.RES.txt).
        m = Y24("MWRV31")
        data_x = np.asarray(m.data_x, dtype=np.float64)
        data_axav = np.asarray(m.data_axav, dtype=np.float64)
        mask = data_x > 0
        wave_um_ref = 1.0 / data_x[mask]
        k_ref = data_axav[mask]
        order = np.argsort(wave_um_ref)
        wave_aa_ref = wave_um_ref[order] * 1e4
        k_norm_ref = k_ref[order] / np.interp(5500.0, wave_aa_ref, k_ref)

        # Test wavelengths: 30 log-spaced points across the full range.
        wave_min, wave_max = wave_aa_ref[0], wave_aa_ref[-1]
        test_waves_aa = np.logspace(np.log10(wave_min), np.log10(wave_max), 30)

        k_tengri = np.asarray(law(jnp.asarray(test_waves_aa)))
        k_ref_interp = np.interp(test_waves_aa, wave_aa_ref, k_norm_ref)

        np.testing.assert_allclose(
            k_tengri,
            k_ref_interp,
            rtol=1e-4,
            atol=0,
            err_msg="y24_mwrv31 does not match dust_extinction.Y24 reference curve",
        )

    def test_y24_mwrv31_published_table_values(self):
        """y24_mwrv31 reproduces published EXT_2.RES rows at their own wavelengths.

        Each row's EXT(Total) is normalized the way tengri normalizes the curve:
        divided by the table linearly interpolated to 5500 Å between the two
        bracketing rows. Evaluating at the row wavelengths leaves no
        interpolation error, so the only difference is float round-off.

        Also asserts the continuum-relative 2175 Å bump and the curve-implied
        R_V within 0.15 of the published 3.08.
        """
        law = resolve_dust_law("y24_mwrv31")

        (w_lo, e_lo), (w_hi, e_hi) = _EXT2_V_BRACKET
        ext_v = e_lo + (e_hi - e_lo) * (0.55 - w_lo) / (w_hi - w_lo)
        waves_aa = np.array([row[1] * 1e4 for row in _EXT2_ROWS])
        expected = np.array([row[2] / ext_v for row in _EXT2_ROWS])
        k_tengri = np.asarray(law(jnp.asarray(waves_aa)))

        for (line, wav_um, _), exp, got in zip(_EXT2_ROWS, expected, k_tengri):
            print(f"  line {line:4d} {wav_um * 1e4:8.1f} Å table={exp:.7f} tengri={got:.7f}")

        np.testing.assert_allclose(
            k_tengri,
            expected,
            rtol=1e-6,
            err_msg="y24_mwrv31 does not reproduce the published EXT_2.RES rows",
        )

        _assert_continuum_relative_bump(law)
        _assert_rv_from_curve(law)

    def test_y24_mwrv31_edge_below_min_wavelength(self):
        """y24_mwrv31 holds the edge value below 406.57 Å (table minimum)."""
        law = resolve_dust_law("y24_mwrv31")
        k_min = np.asarray(law(jnp.array([406.57])))
        k_below = np.asarray(law(jnp.array([300.0])))
        assert jnp.abs(k_below[0] - k_min[0]) < 1e-8

    def test_y24_mwrv31_edge_above_max_wavelength(self):
        """y24_mwrv31 approaches zero above 1e9 Å (table maximum)."""
        law = resolve_dust_law("y24_mwrv31")
        k_max = np.asarray(law(jnp.array([1e9])))
        k_above = np.asarray(law(jnp.array([1e10])))
        assert k_max[0] >= 0.0
        assert k_above[0] <= k_max[0] + 1e-8

    def test_j13_mwrv31_edge_below_min_wavelength(self):
        """j13_mwrv31 holds the edge value below 400 Å (table minimum)."""
        law = resolve_dust_law("j13_mwrv31")
        k_min = np.asarray(law(jnp.array([400.0])))
        k_below = np.asarray(law(jnp.array([300.0])))
        assert jnp.abs(k_below[0] - k_min[0]) < 1e-8

    def test_y24_mwrv31_jit_grad_safe(self):
        """y24_mwrv31 is JIT- and grad-safe."""
        from jax import grad, jit

        law = resolve_dust_law("y24_mwrv31")
        jitted_law = jit(law)
        k = jitted_law(jnp.array([1000.0, 5500.0, 10000.0]))
        assert k.shape == (3,)
        grad_law = grad(lambda x: jnp.sum(law(x)))
        g = grad_law(jnp.array([5500.0]))
        assert np.all(np.isfinite(g)), "non-finite dk/dλ at 5500 Å breaks gradient-based fits"
        assert np.any(g != 0.0), "zero dk/dλ at 5500 Å means the curve is flat where it must slope"

    def test_j13_mwrv31_jit_grad_safe(self):
        """j13_mwrv31 is JIT- and grad-safe."""
        from jax import grad, jit

        law = resolve_dust_law("j13_mwrv31")
        jitted_law = jit(law)
        k = jitted_law(jnp.array([1000.0, 5500.0, 10000.0]))
        assert k.shape == (3,)
        grad_law = grad(lambda x: jnp.sum(law(x)))
        g = grad_law(jnp.array([5500.0]))
        assert np.all(np.isfinite(g)), "non-finite dk/dλ at 5500 Å breaks gradient-based fits"
        assert np.any(g != 0.0), "zero dk/dλ at 5500 Å means the curve is flat where it must slope"
