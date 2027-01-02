# SPDX-License-Identifier: BSD-3-Clause
"""Tests for CB_19 CLOUDY photoionization grid backend.

Tests verify:
- Hβ → L_sun/Q_H unit conversion constant is correct
- CB19GridData NamedTuple structure
- _frac_idx clipping and monotonicity
- _interp_7d returns correct shape and is finite
- CB19Backend fallback/load errors
- predict_nebular_line_luminosities signature and output shape
- predict_nebular_continuum returns zero continuum
- param_spec registrations for nebular='cb19'
- JIT compatibility of prediction functions
- neb_hbfrac wiring: live, midpoint-linear, jit/grad-safe (#2213)

Tests that require data/cb19_templates.h5 are skipped gracefully when missing.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed
from tengri.utils.filter_convention import FilterConvention

pytestmark = pytest.mark.bounds

# ── Fixtures ──────────────────────────────────────────────────────
_CB19_H5 = Path(__file__).resolve().parents[3] / "data" / "cb19_templates.h5"
_SKIP_NO_H5 = pytest.mark.skipif(
    not _CB19_H5.exists(),
    reason="data/cb19_templates.h5 not found; supply one yourself -- "
    "scripts/download_cb19_templates.py cannot currently build it (#2198), "
    "see docs/internal/advanced/cb19_grid.md",
)


@pytest.fixture(scope="module")
def cb19_module():
    return importlib.import_module("tengri.components.nebular.cloudy_cb19")


@pytest.fixture(scope="module")
def fake_grid_data(cb19_module):
    """Build a minimal CB19GridData without an HDF5 file for interpolation tests."""
    mod = cb19_module
    n_oh, n_age, n_u, n_nh, n_co, n_dno, n_hbfrac, n_lines = 7, 5, 6, 4, 3, 3, 2, 10
    log_oh = jnp.linspace(-5.06, -2.58, n_oh)
    log_age = jnp.linspace(6.0, 8.0, n_age)
    log_u = jnp.linspace(-4.0, -1.5, n_u)
    log_nh = jnp.linspace(1.0, 4.0, n_nh)
    log_co = jnp.linspace(-1.0, 0.15, n_co)
    dno = jnp.linspace(-0.25, 0.25, n_dno)
    hbfrac = jnp.array([0.0, 1.0])
    # Random log-space ratios — constant 0.0 (ratio=1.0 = same as Hβ)
    log_ratios = jnp.zeros((n_oh, n_age, n_u, n_nh, n_co, n_dno, n_hbfrac, n_lines))
    waves = jnp.array([1215.67, 1549.0, 4862.68, 5007.0] + [3000.0] * (n_lines - 4))
    return mod.CB19GridData(
        log_OH_grid=log_oh,
        log_age_grid=log_age,
        log_U_grid=log_u,
        log_nH_grid=log_nh,
        log_CO_grid=log_co,
        dNO_grid=dno,
        hbfrac_grid=hbfrac,
        line_wavelengths=waves,
        log_line_ratios=log_ratios,
        log_hb_per_qh=float(np.log10(mod._HB_PER_QH_LSUN)),
    )


# ── Unit conversion constants ─────────────────────────────────────
class TestHbConversionConstant:
    """The Hβ→L/Q_H conversion factor must match Osterbrock & Ferland 2006."""

    def test_hb_per_qh_lsun_value(self, cb19_module):
        """L_Hβ/Q_H = 4.78e-13 erg/photon / 3.828e33 erg/Lsun ≈ 1.249e-46 Lsun s."""
        val = cb19_module._HB_PER_QH_LSUN
        expected = 4.78e-13 / 3.828e33
        assert abs(val - expected) / expected < 1e-6, (
            f"_HB_PER_QH_LSUN={val:.4e} deviates from expected {expected:.4e}"
        )

    def test_hb_per_qh_in_expected_range(self, cb19_module):
        """Value should be ~1.249e-46 Lsun s/photon."""
        val = cb19_module._HB_PER_QH_LSUN
        assert 1.0e-46 < val < 2.0e-46, f"Implausible value: {val:.4e}"

    def test_log_oh_offset(self, cb19_module):
        """_LOG_OH_OFFSET = _LOG_OH_SOLAR - _LOG10_ZSUN ≈ -1.222."""
        from tengri.components.nebular._constants import (
            _LOG10_ZSUN,
            _LOG_OH_OFFSET,
            _LOG_OH_SOLAR,
        )

        assert abs(_LOG_OH_OFFSET - (_LOG_OH_SOLAR - _LOG10_ZSUN)) < 1e-6

    def test_solar_logz_maps_to_solar_logoh(self, cb19_module):
        """At solar metallicity (log10(Z)=_LOG10_ZSUN), log_OH should equal _LOG_OH_SOLAR."""
        from tengri.components.nebular._constants import (
            _LOG10_ZSUN,
            _LOG_OH_OFFSET,
            _LOG_OH_SOLAR,
        )

        log_oh = _LOG10_ZSUN + _LOG_OH_OFFSET
        assert abs(log_oh - _LOG_OH_SOLAR) < 1e-6


# ── _frac_idx ─────────────────────────────────────────────────────
class TestFracIdx:
    def test_exact_grid_points(self, cb19_module):
        """Exact grid point → integer index (fractional part zero)."""
        grid = jnp.array([1.0, 2.0, 3.0, 4.0])
        fi = cb19_module._frac_idx(2.0, grid)
        assert abs(float(fi) - 1.0) < 1e-6

    def test_midpoint(self, cb19_module):
        """Midpoint between grid[1] and grid[2] → fractional index 1.5."""
        grid = jnp.array([0.0, 1.0, 2.0, 3.0])
        fi = cb19_module._frac_idx(1.5, grid)
        assert abs(float(fi) - 1.5) < 1e-5

    def test_clips_below(self, cb19_module):
        """Values below grid minimum clip to index 0.0."""
        grid = jnp.array([1.0, 2.0, 3.0])
        fi = cb19_module._frac_idx(-10.0, grid)
        assert float(fi) == pytest.approx(0.0)

    def test_clips_above(self, cb19_module):
        """Values above grid maximum clip to last valid index (n-2 + frac=1)."""
        grid = jnp.array([1.0, 2.0, 3.0])
        fi = cb19_module._frac_idx(100.0, grid)
        assert float(fi) == pytest.approx(float(len(grid) - 1))


# ── _interp_7d ────────────────────────────────────────────────────
class TestInterp7D:
    def test_constant_grid_returns_constant(self, cb19_module, fake_grid_data):
        """Interpolation on a constant grid (all 0.0) returns 0.0 everywhere (limit test)."""
        grid = fake_grid_data
        grids = (
            grid.log_OH_grid,
            grid.log_age_grid,
            grid.log_U_grid,
            grid.log_nH_grid,
            grid.log_CO_grid,
            grid.dNO_grid,
            grid.hbfrac_grid,
        )
        vals = (-3.0, 7.0, -3.0, 2.0, -0.36, 0.0, 1.0)
        result = cb19_module._interp_7d(grid.log_line_ratios, grids, vals)
        n_lines = grid.log_line_ratios.shape[-1]
        chex.assert_shape(result, (n_lines,))
        chex.assert_tree_all_finite(result)
        np.testing.assert_allclose(np.array(result), 0.0, atol=1e-5)

    def test_interior_point_is_finite_and_bounded(self, cb19_module, fake_grid_data):
        """Result must be finite at an interior point within bounds (bounds test)."""
        grid = fake_grid_data
        grids = (
            grid.log_OH_grid,
            grid.log_age_grid,
            grid.log_U_grid,
            grid.log_nH_grid,
            grid.log_CO_grid,
            grid.dNO_grid,
            grid.hbfrac_grid,
        )
        vals = (-3.5, 7.0, -2.5, 2.0, -0.5, 0.1, 0.5)
        result = cb19_module._interp_7d(grid.log_line_ratios, grids, vals)
        n_lines = grid.log_line_ratios.shape[-1]
        chex.assert_shape(result, (n_lines,))
        chex.assert_tree_all_finite(result)


# ── CB19Backend (with mocked grid) ────────────────────────────────
class TestCB19BackendMocked:
    """Tests using a mocked HDF5 load to avoid needing the real data file."""

    @pytest.fixture
    def backend_with_fake_grid(self, cb19_module, fake_grid_data):
        """CB19Backend with the grid replaced by fake_grid_data."""
        backend = object.__new__(cb19_module.CB19Backend)
        backend.sed_type = "SSP"
        backend.imf = "Kroupa01"
        backend.mup = 100.0
        backend.hbfrac = 1.0
        backend.grid = fake_grid_data
        backend._log_hb_per_qh = fake_grid_data.log_hb_per_qh
        backend._max_neb_log_age = 8.0
        backend._qh_table = None
        backend._qh_log_met = None
        backend._qh_log_age = None
        backend._young_idx = None
        return backend

    def test_predict_line_lums_shape_and_finite(self, backend_with_fake_grid):
        """Line luminosities must be finite with correct shape (bounds test: finiteness)."""
        backend = backend_with_fake_grid
        n_age = 10
        n_lines = backend.grid.line_wavelengths.shape[0]
        ssp_weights = jnp.ones(n_age)
        ssp_log_ages = jnp.linspace(6.0, 9.0, n_age)
        waves, lums = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848
        )
        chex.assert_shape(waves, (n_lines,))
        chex.assert_shape(lums, (n_lines,))
        assert jnp.all(jnp.isfinite(lums)), f"Non-finite values: {lums}"

    def test_hb_conversion_applied(self, backend_with_fake_grid, cb19_module):
        """With all ratios=1.0 (log_ratio=0), L_line/Q_H should equal _HB_PER_QH_LSUN."""
        # The fake grid has log_line_ratios = 0 everywhere (ratio = 10^0 = 1)
        # So L_line/Q_H = ratio × _HB_PER_QH_LSUN = 1 × _HB_PER_QH_LSUN
        # For unit weight, Q_H=1 (fallback), contribution = _HB_PER_QH_LSUN
        backend = backend_with_fake_grid
        # Single young age bin with weight=1, Q_H=1 (no precomputed table → uses 1.0)
        ssp_weights = jnp.array([1.0])
        ssp_log_ages = jnp.array([7.0])  # 10 Myr — young
        _, lums = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848
        )
        expected_per_line = cb19_module._HB_PER_QH_LSUN
        # All lines should equal _HB_PER_QH_LSUN (ratio=1, Q_H=1, weight=1, fesc=0)
        np.testing.assert_allclose(
            np.array(lums),
            expected_per_line,
            rtol=1e-4,
            err_msg="Hβ conversion factor not correctly applied",
        )

    def test_fesc_suppresses_lines(self, backend_with_fake_grid):
        """neb_fesc=1.0 should suppress all lines to zero."""
        backend = backend_with_fake_grid
        ssp_weights = jnp.ones(3)
        ssp_log_ages = jnp.array([7.0, 7.5, 8.0])
        _, lums = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848, neb_fesc=1.0
        )
        np.testing.assert_allclose(np.array(lums), 0.0, atol=1e-30)

    def test_fesc_lya_only_suppresses_lya(self, backend_with_fake_grid):
        """neb_fesc_lya=0.0 with neb_fesc=0.0 suppresses Ly-alpha only."""
        backend = backend_with_fake_grid
        ssp_weights = jnp.ones(3)
        ssp_log_ages = jnp.array([7.0, 7.5, 8.0])
        waves, lums_nofesc = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848, neb_fesc=0.0, neb_fesc_lya=1.0
        )
        _, lums_lya_fesc = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848, neb_fesc=0.0, neb_fesc_lya=0.0
        )
        lya_idx = int(jnp.argmin(jnp.abs(waves - 1215.67)))
        # Ly-alpha should be zeroed
        assert float(lums_lya_fesc[lya_idx]) == pytest.approx(0.0, abs=1e-40)
        # Other lines should be unchanged
        other_mask = np.ones(waves.shape[0], dtype=bool)
        other_mask[lya_idx] = False
        np.testing.assert_allclose(
            np.array(lums_lya_fesc[other_mask]),
            np.array(lums_nofesc[other_mask]),
            rtol=1e-5,
        )

    def test_continuum_is_zero(self, backend_with_fake_grid):
        """CB_19 has no continuum grid — predict_nebular_continuum returns zeros."""
        backend = backend_with_fake_grid
        _wave, cont = backend.predict_nebular_continuum(jnp.ones(3), jnp.ones(3), -1.848)
        assert jnp.all(cont == 0.0), "Continuum must be zero for CB_19"

    def test_predict_sed_shape_and_finite(self, backend_with_fake_grid):
        """SED output has correct shape and is finite (bounds test: finiteness)."""
        backend = backend_with_fake_grid
        n_wave = 50
        ssp_wave = jnp.linspace(1000.0, 10000.0, n_wave)
        sed = backend.predict_nebular_sed(
            jnp.ones(3), ssp_wave, jnp.array([7.0, 7.5, 8.0]), log_z=-1.848
        )
        chex.assert_shape(sed, (n_wave,))
        chex.assert_tree_all_finite(sed)

    def test_predict_sed_units_are_erg_s_hz(self, backend_with_fake_grid, cb19_module):
        """predict_nebular_sed must return erg/s/Hz, not Lsun/Hz.
        Regression test: prior to the fix, ``return neb_sed`` returned Lsun/Hz.
        The correct return is ``neb_sed * _LSUN_ERG``.  We verify by monkey-patching
        predict_nebular_line_luminosities to return a known 1-Lsun line, then checking
        the integrated SED has a peak ≈ 3.828e33 erg/s/Hz (not ≈ 1 Lsun/Hz).
        """
        from tengri.components.nebular._constants import _LSUN_ERG

        backend = backend_with_fake_grid
        # Wavelength grid centered on Hα (6564.61 Å) with a finite line width
        n_wave = 200
        ssp_wave = jnp.linspace(5000.0, 8000.0, n_wave)
        # A single line at 6564.61 Å with luminosity 1.0 Lsun
        _known_wave = jnp.array([6564.61])
        _known_lum = jnp.array([1.0])  # 1 Lsun
        original_fn = backend.predict_nebular_line_luminosities

        def _stub(*args, **kwargs):
            return _known_wave, _known_lum

        backend.predict_nebular_line_luminosities = _stub
        try:
            sed = backend.predict_nebular_sed(
                jnp.ones(1),
                ssp_wave,
                jnp.array([7.0]),
                log_z=-1.848,
                line_sigma_kms=600,
            )
        finally:
            backend.predict_nebular_line_luminosities = original_fn
        # Integrated line (trapezoid over freq) should equal 1 Lsun erg/s ≈ 3.828e33 erg/s.
        # Convert wavelength grid (Å) to frequency (Hz) for integration.
        _C_CGS = 2.998e18  # Å/s
        nu = _C_CGS / ssp_wave  # decreasing
        # sed is on ssp_wave grid; integrate |dnu| = integrate along reversed axis
        sed_np = np.array(sed)
        nu_np = np.array(nu)
        # Flip so nu is increasing, then trapezoid
        total_lum = float(np.trapezoid(sed_np[::-1], nu_np[::-1]))
        # Should be within a factor of 2 of 1 Lsun (≈ 3.828e33 erg/s)
        # A large fraction of the line power sits within our wavelength window.
        assert total_lum > 0.1 * _LSUN_ERG, (
            f"Integrated nebular luminosity {total_lum:.3e} erg/s is too low — "
            f"expected ~{_LSUN_ERG:.3e} erg/s (1 Lsun). "
            f"This likely means the Lsun→erg/s/Hz conversion is missing from "
            f"CB19Backend.predict_nebular_sed (unit bug reverted)."
        )
        assert total_lum < 10.0 * _LSUN_ERG, (
            f"Integrated nebular luminosity {total_lum:.3e} erg/s is too high — "
            f"expected ~{_LSUN_ERG:.3e} erg/s (1 Lsun)."
        )

    def test_repr(self, backend_with_fake_grid):
        assert "CB19Backend" in repr(backend_with_fake_grid)
        assert "SSP" in repr(backend_with_fake_grid)


# ── JIT compatibility ─────────────────────────────────────────────
class TestJITCompatibility:
    def test_interp_7d_jittable(self, cb19_module, fake_grid_data):
        """_interp_7d must trace without errors under jax.jit."""
        grid = fake_grid_data
        grids = (
            grid.log_OH_grid,
            grid.log_age_grid,
            grid.log_U_grid,
            grid.log_nH_grid,
            grid.log_CO_grid,
            grid.dNO_grid,
            grid.hbfrac_grid,
        )

        @jax.jit
        def _call(log_oh, neb_hbfrac):
            return cb19_module._interp_7d(
                grid.log_line_ratios,
                grids,
                (log_oh, 7.0, -3.0, 2.0, -0.36, 0.0, neb_hbfrac),
            )

        result = _call(jnp.array(-3.2), jnp.array(0.5))
        assert result.shape[0] == grid.log_line_ratios.shape[-1]
        chex.assert_tree_all_finite(result)

    def test_predict_lines_jittable(self, cb19_module, fake_grid_data):
        """predict_nebular_line_luminosities must be JIT-traceable, including
        under a traced ``neb_hbfrac`` (#2213 -- the sibling axes' pattern)."""
        backend = object.__new__(cb19_module.CB19Backend)
        backend.hbfrac = 1.0
        backend.grid = fake_grid_data
        backend._log_hb_per_qh = fake_grid_data.log_hb_per_qh
        backend._max_neb_log_age = 8.0
        backend._qh_table = None
        backend._qh_log_met = None
        backend._qh_log_age = None
        backend._young_idx = None

        @jax.jit
        def _call(log_z, neb_hbfrac):
            _, lums = backend.predict_nebular_line_luminosities(
                jnp.ones(5),
                jnp.linspace(6.5, 8.5, 5),
                log_z,
                neb_hbfrac=neb_hbfrac,
            )
            return lums

        result = _call(jnp.array(-1.848), jnp.array(0.3))
        chex.assert_tree_all_finite(result)


# ── preintegrate_for_photometry: CLOUDY-shape duck-typed surface ──
class TestPreintegrateForPhotometry:
    """The duck-typed surface CB19Backend exposes for the hybrid kernel.
    The kernel's nebular preint branch (``_kernels/hybrid.py``) reads:
    ``_has_preint_photometry``, ``_preint_continuum``, ``_preint_lines``,
    ``_line_lum_collapsed``, ``_qh_table``, ``_qh_log_met``, ``_qh_log_age``,
    ``_young_idx``, ``grid.line_wavelengths``. After
    ``preintegrate_for_photometry`` runs, all of these must exist and have
    shapes/units the kernel can consume.
    """

    @pytest.fixture
    def backend_for_preint(self, cb19_module, fake_grid_data):
        """CB19Backend stub bypassing HDF5 I/O — same pattern as backend_with_fake_grid."""
        backend = object.__new__(cb19_module.CB19Backend)
        backend.sed_type = "SSP"
        backend.imf = "Kroupa01"
        backend.mup = 100.0
        backend.hbfrac = 1.0
        backend.grid = fake_grid_data
        backend._log_hb_per_qh = fake_grid_data.log_hb_per_qh
        backend._max_neb_log_age = 8.0
        backend._qh_table = None
        backend._qh_log_met = None
        backend._qh_log_age = None
        backend._young_idx = None
        backend._preint_continuum = None
        backend._preint_lines = None
        backend._line_lum_collapsed = None
        backend._has_preint_photometry = False
        return backend

    @pytest.fixture
    def synthetic_filters(self):
        fw = [
            np.linspace(3000.0, 5000.0, 32),
            np.linspace(5000.0, 7000.0, 32),
            np.linspace(7000.0, 9000.0, 32),
        ]
        ft = [np.exp(-0.5 * ((w - w.mean()) / (0.3 * np.ptp(w))) ** 2) for w in fw]
        return fw, ft

    def test_sets_flag_and_attributes(self, backend_for_preint, synthetic_filters):
        """After call, the duck-typed attributes must exist and be populated."""
        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL
        )
        assert backend_for_preint._has_preint_photometry is True
        assert backend_for_preint._preint_continuum is not None
        assert backend_for_preint._preint_lines is not None
        assert backend_for_preint._line_lum_collapsed is not None

    def test_continuum_shape_and_zeros(self, backend_for_preint, synthetic_filters):
        """CB19 has no nebular continuum — _preint_continuum.phot must be all zeros
        with shape (n_met, n_age, n_logU, n_filt)."""
        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL
        )
        cont = backend_for_preint._preint_continuum
        n_met = backend_for_preint.grid.log_OH_grid.shape[0]
        n_age = backend_for_preint.grid.log_age_grid.shape[0]
        n_u = backend_for_preint.grid.log_U_grid.shape[0]
        assert cont.phot.shape == (n_met, n_age, n_u, len(fw))
        assert bool(jnp.all(cont.phot == 0.0))

    def test_axis0_relabeled_to_absolute_logz(self, backend_for_preint, synthetic_filters):
        """Axis 0 of the preint surface must be absolute log10(Z), not log10(O/H).
        The kernel queries with ``_gas_z`` (absolute log10(Z)); the relabeling
        makes ``log_OH_grid - _LOG_OH_OFFSET`` land on the right coordinate.
        """
        from tengri.components.nebular._constants import _LOG_OH_OFFSET

        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL
        )
        cont = backend_for_preint._preint_continuum
        expected = backend_for_preint.grid.log_OH_grid - _LOG_OH_OFFSET
        np.testing.assert_allclose(np.array(cont.axes[0]), np.array(expected), atol=1e-6)

    def test_line_lum_collapsed_shape_and_units(self, backend_for_preint, synthetic_filters):
        """``_line_lum_collapsed`` must have shape (n_met, n_age, n_logU, n_lines)
        and contain log10(L_line/Q_H) [Lsun·s/photon] — i.e. log_line_ratios + log_hb_per_qh."""
        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL
        )
        n_met = backend_for_preint.grid.log_OH_grid.shape[0]
        n_age = backend_for_preint.grid.log_age_grid.shape[0]
        n_u = backend_for_preint.grid.log_U_grid.shape[0]
        n_lines = backend_for_preint.grid.line_wavelengths.shape[0]
        chex.assert_shape(backend_for_preint._line_lum_collapsed, (n_met, n_age, n_u, n_lines))
        # fake grid is all 0.0 ratios → collapsed value = log_hb_per_qh
        np.testing.assert_allclose(
            np.array(backend_for_preint._line_lum_collapsed),
            backend_for_preint._log_hb_per_qh,
            atol=1e-6,
        )

    def test_line_filter_weights_shape(self, backend_for_preint, synthetic_filters):
        """``_preint_lines.line_filter_weights`` must be (n_lines, n_filt) finite floats."""
        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL
        )
        weights = backend_for_preint._preint_lines.line_filter_weights
        n_lines = backend_for_preint.grid.line_wavelengths.shape[0]
        assert weights.shape == (n_lines, len(fw))
        chex.assert_tree_all_finite(weights)

    def test_fixed_collapses_axis(self, backend_for_preint, synthetic_filters):
        """Passing ``fixed={2: -3.0}`` must drop the log_U axis from line_lum and
        from _preint_lines.axes."""
        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, fixed={2: -3.0}, convention=FilterConvention.BESSELL
        )
        n_met = backend_for_preint.grid.log_OH_grid.shape[0]
        n_age = backend_for_preint.grid.log_age_grid.shape[0]
        n_lines = backend_for_preint.grid.line_wavelengths.shape[0]
        chex.assert_shape(backend_for_preint._line_lum_collapsed, (n_met, n_age, n_lines))
        assert len(backend_for_preint._preint_lines.axes) == 2

    def test_preint_lines_agree_with_runtime_at_grid_point(
        self, backend_for_preint, synthetic_filters
    ):
        """Numerical equivalence: at an exact grid point, the preint-surface
        line luminosities must match what ``predict_nebular_line_luminosities``
        would compute with the same gas conditions and a unit Q_H input.
        At an exact grid point, triweight interpolation reduces to the on-grid
        value, so any disagreement here would indicate a bookkeeping bug in the
        units/relabeling rather than an interp-method difference.
        """
        from tengri.utils.grid_interp import interp_nd_triweight

        fw, ft = synthetic_filters
        b = backend_for_preint
        b.preintegrate_for_photometry(fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL)
        # Pick an exact interior grid point — last met index, middle age, middle U.
        log_oh_idx, age_idx, u_idx = 4, 2, 3
        log_oh = float(b.grid.log_OH_grid[log_oh_idx])
        log_age = float(b.grid.log_age_grid[age_idx])
        log_U = float(b.grid.log_U_grid[u_idx])
        from tengri.components.nebular._constants import _LOG_OH_OFFSET

        log_z_abs = log_oh - _LOG_OH_OFFSET
        # Preint path: interp the relabeled grid at the absolute-Z coordinate.
        log_lum_per_qh_preint = interp_nd_triweight(
            b._line_lum_collapsed,
            b._preint_lines.axes,
            b._preint_lines.edges,
            (jnp.array(log_z_abs), jnp.array(log_age), jnp.array(log_U)),
        )
        # Runtime path: the on-grid value of log_line_ratios + log_hb_per_qh
        # (the only collapses are on axes 3,4,5 at exactly the defaults — but
        # since the fake grid is constant across those axes, the collapse is
        # value-preserving).
        on_grid = b.grid.log_line_ratios[log_oh_idx, age_idx, u_idx, :, :, :, :, :]
        # Average over axes 3,4,5,6 (nH, CO, dNO, HbFrac -- all collapsed by
        # preintegrate_for_photometry) should equal a single grid value
        # (constant fake grid).
        runtime_log_lum = float(on_grid.mean()) + b._log_hb_per_qh
        np.testing.assert_allclose(
            np.array(log_lum_per_qh_preint),
            runtime_log_lum * np.ones_like(np.array(log_lum_per_qh_preint)),
            atol=1e-5,
        )

    def test_kernel_consumer_path_traces_under_jit(self, backend_for_preint, synthetic_filters):
        """Mirror the kernel's line-projection path and verify it's JIT-traceable.
        This is a structural test of the duck-typed surface: the exact code path
        the kernel executes must compose with ``jax.jit`` without retracing or
        raising.
        """
        from tengri.utils.grid_interp import interp_nd_triweight

        fw, ft = synthetic_filters
        backend_for_preint.preintegrate_for_photometry(
            fw, ft, 0.5, 1.0e28, convention=FilterConvention.BESSELL
        )
        line_lum = backend_for_preint._line_lum_collapsed
        line_axes = backend_for_preint._preint_lines.axes
        line_edges = backend_for_preint._preint_lines.edges
        line_weights = backend_for_preint._preint_lines.line_filter_weights

        @jax.jit
        def _line_phot(log_z, log_age, log_U, qh):
            log_lum_per_qh = interp_nd_triweight(
                line_lum, line_axes, line_edges, (log_z, log_age, log_U)
            )
            total_line_lum = qh * (10.0**log_lum_per_qh)
            return jnp.einsum("l,lf->f", total_line_lum, line_weights)

        out = _line_phot(jnp.array(-2.0), jnp.array(7.0), jnp.array(-3.0), jnp.array(1e54))
        assert out.shape == (len(fw),)
        chex.assert_tree_all_finite(out)


# ── Missing HDF5 file raises FileNotFoundError ────────────────────
class TestMissingH5:
    def test_load_raises_file_not_found(self, cb19_module):
        """load_cb19_grid raises FileNotFoundError with helpful message."""
        with pytest.raises(FileNotFoundError, match=r"cb19_templates\.h5"):
            cb19_module.load_cb19_grid(filepath="/nonexistent/path/cb19_templates.h5")

    def test_backend_init_raises_file_not_found(self, cb19_module):
        """CB19Backend init raises FileNotFoundError when HDF5 missing."""
        with pytest.raises(FileNotFoundError, match=r"cb19_templates\.h5"):
            cb19_module.CB19Backend(grid_path="/nonexistent/path/cb19_templates.h5")


# ── param_spec integration ────────────────────────────────────────
class TestParamSpec:
    _CLOUDY_GRID = Path(__file__).resolve().parents[3] / "data" / "cloudy_grid_bpss.h5"
    _SKIP_NO_GRID = pytest.mark.skipif(
        not (Path(__file__).resolve().parents[3] / "data" / "cloudy_grid_bpss.h5").exists(),
        reason="cloudy_grid_bpss.h5 not found",
    )

    def test_cb19_nebular_mode_registers_base_params(self):
        """nebular='cb19' registers the standard neb_logU, neb_logZ_gas params."""
        from tengri.parameters.parameters import Parameters

        spec = Parameters(nebular="cb19", mean_sfh_type=["dpl", "field"])
        assert "neb_logU" in spec._param_registry
        assert "neb_logZ_gas" in spec._param_registry

    def test_cb19_nebular_mode_registers_cb19_params(self):
        """nebular='cb19' registers neb_log_nH, neb_co, neb_dno, neb_hbfrac."""
        from tengri.parameters.parameters import Parameters

        spec = Parameters(nebular="cb19", mean_sfh_type=["dpl", "field"])
        for pname in ("neb_log_nH", "neb_co", "neb_dno", "neb_hbfrac"):
            assert pname in spec._param_registry, f"Missing param: {pname}"

    @_SKIP_NO_GRID
    def test_cloudy_mode_does_not_register_cb19_params(self):
        """nebular='cloudy' should NOT include the CB_19-specific extra params."""
        from tengri.parameters.parameters import Parameters

        spec = Parameters(
            nebular="cloudy",
            cloudy_grid_path=str(self._CLOUDY_GRID),
            mean_sfh_type=["dpl", "field"],
        )
        for pname in ("neb_log_nH", "neb_co", "neb_dno", "neb_hbfrac"):
            assert pname not in spec._param_registry, (
                f"Param {pname} should not be in cloudy mode registry"
            )

    def test_cb19_param_defaults(self):
        """CB_19 params should have physically sensible default values."""
        from tengri.parameters.parameters import Fixed, Parameters

        spec = Parameters(nebular="cb19", mean_sfh_type=["dpl", "field"])
        defaults = spec._defaults
        assert isinstance(defaults["neb_log_nH"], Fixed)
        assert abs(float(defaults["neb_log_nH"].value) - 2.0) < 1e-6  # n_H=100
        assert isinstance(defaults["neb_co"], Fixed)
        assert abs(float(defaults["neb_co"].value) - (-0.36)) < 1e-6  # near-solar
        assert isinstance(defaults["neb_hbfrac"], Fixed)
        assert abs(float(defaults["neb_hbfrac"].value) - 1.0) < 1e-6  # radiation-bounded


# ── Real HDF5 file tests (skipped if file missing) ────────────────
@_SKIP_NO_H5
class TestCB19WithRealH5:
    def test_load_default_group(self, cb19_module):
        """Load SSP/Kroupa01/mu100 group and verify shapes."""
        grid = cb19_module.load_cb19_grid(sed_type="SSP", imf="Kroupa01", mup=100.0)
        assert grid.log_line_ratios.ndim == 8
        n_oh, _n_age, n_u, n_nh, _n_co, _n_dno, n_hbfrac, _n_lines = grid.log_line_ratios.shape
        assert n_oh == 7
        assert n_u == 6
        assert n_nh == 4
        assert n_hbfrac == 2, "HbFrac axis must retain both grid nodes (#2213)"

    def test_line_wavelengths_match_vacuum(self, cb19_module):
        """Verify key vacuum wavelengths are present (Hβ=4862.68 Å, Hα=6564.61 Å)."""
        grid = cb19_module.load_cb19_grid()
        waves = np.array(grid.line_wavelengths)
        assert np.any(np.abs(waves - 4862.68) < 1.0), "Hβ not found"
        assert np.any(np.abs(waves - 6564.61) < 1.0), "Hα not found"

    def test_no_all_nan_slices_at_solar(self, cb19_module):
        """At solar metallicity and fiducial parameters, most lines should be finite."""
        grid = cb19_module.load_cb19_grid()
        # solar-ish OH index (≈ -3.07)
        oh_idx = int(jnp.argmin(jnp.abs(grid.log_OH_grid - (-3.07))))
        age_idx = int(jnp.argmin(jnp.abs(grid.log_age_grid - 7.0)))  # 10 Myr
        u_idx = int(jnp.argmin(jnp.abs(grid.log_U_grid - (-3.0))))
        hb_idx = int(jnp.argmin(jnp.abs(grid.hbfrac_grid - 1.0)))  # radiation-bounded
        slice_ = np.array(grid.log_line_ratios[oh_idx, age_idx, u_idx, 1, 1, 1, hb_idx, :])
        n_finite = np.sum(np.isfinite(slice_))
        n_total = len(slice_)
        assert n_finite > n_total * 0.5, (
            f"Too many NaN lines at solar/10Myr/logU=-3: {n_total - n_finite}/{n_total}"
        )

    def test_hb_ratio_is_unity(self, cb19_module):
        """Hβ itself should have ratio = 1.0 (log10 = 0.0) by definition."""
        grid = cb19_module.load_cb19_grid()
        waves = np.array(grid.line_wavelengths)
        hb_idx = np.argmin(np.abs(waves - 4862.68))
        hbfrac_idx = int(jnp.argmin(jnp.abs(grid.hbfrac_grid - 1.0)))  # radiation-bounded
        hb_log_ratio = float(grid.log_line_ratios[3, 10, 2, 1, 1, 1, hbfrac_idx, hb_idx])
        assert abs(hb_log_ratio - 0.0) < 0.05, f"Hβ log10(ratio) = {hb_log_ratio:.3f} ≠ 0.0"

    def test_hbfrac_axis_retains_both_nodes(self, cb19_module):
        """The shipped grid's two HbFrac nodes are ``[0.0, 1.0]`` (#2213)."""
        grid = cb19_module.load_cb19_grid()
        np.testing.assert_allclose(np.array(grid.hbfrac_grid), [0.0, 1.0])


# ── _init_nebular dispatch regression (issue #361) ────────────────
@_SKIP_NO_H5
class TestSEDModelInitNebularDispatch:
    """``neb={'type': 'cb19'}`` must instantiate ``CB19Backend``.

    Before the fix, ``_init_nebular`` had no ``elif "cb19":`` branch, so the
    requested mode silently fell through to ``BakedInBackend()`` and every
    ``Prediction.lines.*`` accessor returned NaN.  See issue #361.
    """

    def test_cb19_mode_uses_cb19_backend(self, ssp_data_bc03):
        """Building a model with neb='cb19' should wire CB19Backend, not BakedInBackend."""
        # Bare grid on purpose (#3465): this is a dispatch check. An explicit wNE grid with
        # no bare twin is refused by CB19 (CB19WNESSPError), which is tested on its own.
        import tengri
        from tengri.components.nebular import BakedInBackend, CB19Backend

        model = tengri.SEDModel.build(
            ssp_data_bc03,
            sfh={
                "type": "tsnorm",
                "all_params": tengri.Fixed(tengri.DEFAULT),
                "log_total_mass": 10.0,
                "peak_lbt_gyr": 2.0,
                "width_gyr": 1.0,
                "skew": 0.2,
                "trunc": 3.0,
                "logzsol": -0.1,
            },
            dust_attenuation={
                "law": "power_law",
                "type": "two_component",
                "all_params": tengri.Fixed(tengri.DEFAULT),
                "tau_bc": 0.2,
                "tau_diff": 0.1,
                "slope": -0.7,
            },
            neb={"type": "cb19", "all_params": tengri.Fixed(tengri.DEFAULT)},
            redshift=Fixed(0.1),
        )
        assert model.spec.nebular_mode == "cb19"
        assert isinstance(model._nebular_backend, CB19Backend)
        assert not isinstance(model._nebular_backend, BakedInBackend)


# ── neb_hbfrac wiring (#2213) ──────────────────────────────────────
#
# The shipped ``data/cb19_templates.h5`` is not usable for any content-fact
# assertion here: measured directly (scratch probe) on the real, tracked-
# elsewhere file, its two HbFrac nodes are bit-identical (max|diff| = 0.0
# across every OH/age/U/nH/CO/dNO combination) -- the same placeholder gap
# #2181 found for neb_log_nH / neb_co / neb_dno, tracked pending the #2198
# 3MdB erratum. But ``data/cb19_templates.h5`` is untracked, and on a machine
# without it (every CI runner) ``tests/conftest.py``'s ``pytest_configure``
# writes its own synthetic stand-in at that exact path
# (``_create_cb19_fixture_if_missing``) -- so "what the shipped path
# contains" is machine-dependent, not a fixed fact a test can assert (the
# same problem ``usable_cb19_grid_path``/``_cb19_grid_is_degenerate`` in
# ``tests/conftest.py`` exist to name generally). Every test below that
# depends on the grid's *content* is therefore hermetic: it writes its own
# synthetic grid via ``write_synthetic_cb19_grid`` (varying HbFrac by default
# since #2213, or ``vary_hbfrac=False`` for the one test that wants it flat)
# rather than reading ``data/cb19_templates.h5``, so the assertion holds
# regardless of what any given machine happens to have on disk at that path.
# The one exception,
# ``test_hbfrac_default_matches_pre_fix_behavior_on_shipped_grid``, reads the
# default path deliberately: its claim (the default-resolved call is
# bit-identical to the explicit ``neb_hbfrac=1.0`` call) holds for *any* grid
# content, so it is unaffected by which file -- real or CI-synthetic -- sits
# at that path.
class TestHbFracWiring:
    @pytest.fixture
    def synthetic_backend(self, tmp_path, synthetic_ssp_wide):
        """A real CB19Backend loaded from a synthetic grid varying every axis.

        Built with ``ssp_data`` (rather than bare ``grid_path=``): without it,
        ``_log_qh_scale`` stays at its 0.0 fallback (no ionizing flux to
        normalize against) and ``_lum_scale`` sits at ~1.2e-46. Before #2306,
        the cotangent flowing back through ``_frac_idx``'s ``float32`` cast on
        the interpolation coordinate would underflow to bit-exact zero, silencing
        *every* CB19 grid-axis gradient. The fix (#2306) preserves the
        interpolation coordinate in float64 to prevent this underflow.
        ``synthetic_ssp_wide`` reaches down to the Lyman limit, giving Q_H (and
        so ``_lum_scale``) its normal ~O(1-1e20) production-path scale, which
        matches how ``SEDModel.build`` always constructs this backend
        (``CB19Backend(ssp_data=ssp_data)``, never bare). The bare-backend arm
        lives in tests/regression/bug/test_bug_2306_cb19_bare_backend_gradients.py.
        """
        from tengri.components.nebular.cloudy_cb19 import CB19Backend
        from tests._cb19_grid import write_synthetic_cb19_grid

        grid_path = write_synthetic_cb19_grid(tmp_path / "cb19_templates.h5")
        return CB19Backend(grid_path=grid_path, ssp_data=synthetic_ssp_wide)

    @pytest.mark.regression_bug
    def test_hbfrac_is_live_regression(self, synthetic_backend):
        """neb_hbfrac=1.0 vs 0.0 give materially different line luminosities.

        Regression for #2213: before the fix, ``neb_hbfrac`` had no runtime
        consumer at all, so this assertion failed for *every* value -- the
        parameter was declared but bit-exactly inert. Uses the synthetic grid
        (see module note above); mirrors the shape of the sibling
        ``neb_log_nH`` / ``neb_co`` / ``neb_dno`` tests in this file
        (``test_fesc_suppresses_lines`` et al.) -- vary one axis, hold the
        rest fixed, compare.
        """
        backend = synthetic_backend
        ssp_weights = jnp.ones(3)
        ssp_log_ages = jnp.array([6.5, 7.0, 7.5])
        common = dict(log_z=-1.848, neb_logU=-3.0, neb_log_nH=2.0, neb_co=-0.36, neb_dno=0.0)
        _, lums_rad = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, neb_hbfrac=1.0, **common
        )
        _, lums_matter = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, neb_hbfrac=0.0, **common
        )
        rel_diff = jnp.abs(lums_rad - lums_matter) / jnp.maximum(lums_rad, 1e-300)
        assert float(jnp.max(rel_diff)) > 1e-3, (
            "neb_hbfrac=1.0 and neb_hbfrac=0.0 gave the same line luminosities "
            "on a grid engineered to vary along HbFrac -- the axis is not wired"
        )

    @_SKIP_NO_H5
    @pytest.mark.regression_bug
    def test_hbfrac_default_matches_pre_fix_behavior_on_shipped_grid(self, cb19_module):
        """Default (unset) neb_hbfrac reproduces the old radiation-bounded slice.

        The compatibility half of #2213's fix: before the fix,
        ``CB19Backend()`` bare-constructed always read the radiation-bounded
        (HbFrac=1.0) slice, collapsed at load time. After the fix, the default
        (``neb_hbfrac=None`` falling back to ``self.hbfrac=1.0``) must select
        the *identical* slice. Verified directly against the real shipped
        grid -- no synthetic stand-in needed for a same-value comparison.
        """
        backend = cb19_module.CB19Backend()
        ssp_weights = jnp.ones(3)
        ssp_log_ages = jnp.array([6.5, 7.0, 7.5])
        _, lums_default = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848
        )
        _, lums_explicit_rad = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, log_z=-1.848, neb_hbfrac=1.0
        )
        np.testing.assert_array_equal(
            np.array(lums_default),
            np.array(lums_explicit_rad),
            err_msg="default neb_hbfrac must bit-exactly match the explicit "
            "radiation-bounded (1.0) value it falls back to",
        )

    @pytest.mark.regression_bug
    def test_check_cb19_free_params_refuses_hbfrac_on_a_flat_grid(self, cb19_module, tmp_path):
        """``check_cb19_free_params`` refuses ``neb_hbfrac`` when its axis is flat.

        The pinned contract (#2181, extended to HbFrac by #2213): the
        flat-axis guard (``cb19_flat_axis_params`` / ``check_cb19_free_params``)
        *covers* the HbFrac axis, exactly as it already covers ``neb_log_nH``
        / ``neb_co`` / ``neb_dno``. This is a claim about the guard's
        coverage, not about what ``data/cb19_templates.h5`` happens to
        contain on any given machine -- see the ``#2198``/``#2181`` prose in
        this module's docstring and the ``neb_hbfrac`` declaration comment
        (``components/nebular/_params.py``) for that separate,
        machine-dependent fact.

        Deliberately hermetic: builds its own grid with
        ``write_synthetic_cb19_grid(..., vary_hbfrac=False)`` rather than
        reading the shipped path. ``data/cb19_templates.h5`` is untracked
        (#2198) and CI writes its own synthetic stand-in there at collection
        time (``tests/conftest.py``'s ``_create_cb19_fixture_if_missing``);
        since #2213 gave that stand-in real HbFrac variation (to support the
        *other* tests in this class), a version of this test reading the
        shipped path passes or fails depending on which grid a given machine
        happens to have on disk -- exactly the trap
        ``usable_cb19_grid_path``/``_cb19_grid_is_degenerate`` in
        ``tests/conftest.py`` exist to name for the general case. It must
        not be gated on ``data/cb19_templates.h5`` existing, and must not
        skip when the loaded grid turns out non-flat: either would skip
        exactly when it would otherwise catch a regression.
        """
        from tengri.config.exceptions import ParameterError
        from tests._cb19_grid import write_synthetic_cb19_grid

        grid_path = write_synthetic_cb19_grid(tmp_path / "cb19_templates.h5", vary_hbfrac=False)
        grid = cb19_module.load_cb19_grid(filepath=grid_path)
        flat = cb19_module.cb19_flat_axis_params(grid)
        assert "neb_hbfrac" in flat, (
            "cb19_flat_axis_params did not report neb_hbfrac on a grid whose "
            "HbFrac axis was deliberately written flat"
        )
        with pytest.raises(ParameterError, match="neb_hbfrac"):
            cb19_module.check_cb19_free_params(grid, {"neb_hbfrac"}, grid_path=grid_path)

    @pytest.mark.contract
    def test_hbfrac_midpoint_is_mean_of_endpoints(self, cb19_module, synthetic_backend):
        """neb_hbfrac=0.5's log10(ratio) equals the mean of the two end-members.

        The defining property of a linear interpolant over a 2-node axis
        (brief item b): ``_interp_7d`` (via ``map_coordinates(order=1)``) is
        linear in **log10-ratio space**, not in the final linear-luminosity
        space -- the arithmetic mean of the log10 ratios is the
        (log10 of the) *geometric* mean of the linear ratios, not their
        arithmetic mean. Checked directly on ``_interp_7d``'s output (mirrors
        ``TestInterp7D`` and the general ``_frac_idx`` midpoint test,
        ``TestFracIdx.test_midpoint``) and cross-checked end to end through
        ``predict_nebular_line_luminosities`` via the geometric-mean identity.
        """
        grid = synthetic_backend.grid
        grids = (
            grid.log_OH_grid,
            grid.log_age_grid,
            grid.log_U_grid,
            grid.log_nH_grid,
            grid.log_CO_grid,
            grid.dNO_grid,
            grid.hbfrac_grid,
        )
        point = (-3.0, 7.0, -3.0, 2.0, -0.36, 0.0)
        log_ratio_0 = cb19_module._interp_7d(grid.log_line_ratios, grids, (*point, 0.0))
        log_ratio_1 = cb19_module._interp_7d(grid.log_line_ratios, grids, (*point, 1.0))
        log_ratio_mid = cb19_module._interp_7d(grid.log_line_ratios, grids, (*point, 0.5))
        np.testing.assert_allclose(
            np.array(log_ratio_mid),
            0.5 * (np.array(log_ratio_0) + np.array(log_ratio_1)),
            atol=1e-6,
        )

        # End to end: the geometric-mean identity this implies for the final
        # (linear) line luminosities, since every other multiplicative factor
        # in predict_nebular_line_luminosities is neb_hbfrac-independent.
        backend = synthetic_backend
        ssp_weights = jnp.ones(3)
        ssp_log_ages = jnp.array([6.5, 7.0, 7.5])
        common = dict(log_z=-1.848, neb_logU=-3.0, neb_log_nH=2.0, neb_co=-0.36, neb_dno=0.0)
        _, lums_0 = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, neb_hbfrac=0.0, **common
        )
        _, lums_1 = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, neb_hbfrac=1.0, **common
        )
        _, lums_mid = backend.predict_nebular_line_luminosities(
            ssp_weights, ssp_log_ages, neb_hbfrac=0.5, **common
        )
        np.testing.assert_allclose(
            np.array(lums_mid),
            np.sqrt(np.array(lums_0) * np.array(lums_1)),
            rtol=1e-5,
        )

    @pytest.mark.contract
    def test_all_params_free_frees_hbfrac(self):
        """``neb={'type': 'cb19', 'all_params': FREE}`` frees neb_hbfrac at (0, 1)."""
        import tengri
        from tengri import FREE, Uniform

        spec = tengri.parse_groups(
            sfh={"type": "dpl", "all_params": tengri.Fixed(tengri.DEFAULT)},
            neb={"type": "cb19", "all_params": FREE},
            redshift=tengri.Fixed(0.1),
        )
        assert "neb_hbfrac" in spec.free_params
        assert spec.get_distribution("neb_hbfrac") == Uniform(0.0, 1.0)

    @pytest.mark.contract
    def test_explicit_hbfrac_free_resolves_declared_prior(self):
        """``neb={'type': 'cb19', 'hbfrac': FREE}`` resolves to the declared prior."""
        import tengri
        from tengri import FREE, Uniform

        spec = tengri.parse_groups(
            sfh={"type": "dpl", "all_params": tengri.Fixed(tengri.DEFAULT)},
            neb={"type": "cb19", "hbfrac": FREE},
            redshift=tengri.Fixed(0.1),
        )
        assert "neb_hbfrac" in spec.free_params
        assert spec.get_distribution("neb_hbfrac") == Uniform(0.0, 1.0)

    @pytest.mark.gradient
    def test_hbfrac_gradient_finite_and_nonzero(self, synthetic_backend):
        """d(line flux)/d(neb_hbfrac) is finite and nonzero under jit (#2213).

        The parameter is on the fit path now; a zero or non-finite gradient
        would leave a sampler unable to move it despite it being declared
        free. Uses the synthetic grid -- see module note above for why the
        shipped grid cannot support this claim.
        """
        backend = synthetic_backend
        ssp_weights = jnp.ones(3)
        ssp_log_ages = jnp.array([6.5, 7.0, 7.5])

        @jax.jit
        def total_flux(neb_hbfrac):
            _, lums = backend.predict_nebular_line_luminosities(
                ssp_weights,
                ssp_log_ages,
                log_z=-1.848,
                neb_logU=-3.0,
                neb_log_nH=2.0,
                neb_co=-0.36,
                neb_dno=0.0,
                neb_hbfrac=neb_hbfrac,
            )
            return jnp.sum(lums)

        grad = jax.grad(total_flux)(jnp.array(0.5))
        assert jnp.isfinite(grad), f"gradient is non-finite: {grad}"
        assert float(jnp.abs(grad)) > 0.0, "gradient is exactly zero: neb_hbfrac is inert"

    @pytest.mark.regression_bug
    def test_component_threads_neb_hbfrac_to_backend(self, synthetic_backend):
        """params['neb_hbfrac'] must flow through NebularSEDComponent to the backend.

        The tests above all drive ``CB19Backend`` directly, so none of them
        exercises the *component* seam a real fit goes through:
        ``NebularSEDComponent.apply`` splats ``_backend_accepted_params(type(
        self.backend))`` (component.py, the ``for _name in ...`` loop feeding
        ``common_kwargs``) into the backend call, and that set is read off
        ``_BACKEND_OPTIONAL_PARAMS``. Every test above stays green if
        ``"neb_hbfrac"`` is dropped from ``_BACKEND_OPTIONAL_PARAMS`` -- exactly
        the #2213 trap (declared and backend-live, but never threaded from
        ``params``) -- because none of them go through this component.
        Verified directly: removing the entry from ``_BACKEND_OPTIONAL_PARAMS``
        and rerunning ``TestHbFracWiring`` leaves the other 7 tests passing.

        Drives ``NebularSEDComponent.apply`` (not the bare backend) with a
        CB19Backend on the synthetic varied-HbFrac grid -- the shipped grid's
        bit-identical end-members would make this assertion false on
        correctly-wired code (see the module note above).
        """
        from tengri.components.nebular.component import (
            NebularSEDComponent,
            NebularSEDComponentConfig,
        )
        from tengri.protocols import DerivedState, ForwardState

        comp = NebularSEDComponent(
            config=NebularSEDComponentConfig(backend="cb19"),
            backend=synthetic_backend,
        )

        n_wave = 50
        wave = jnp.linspace(1000.0, 9000.0, n_wave)
        ssp_ages_yr = jnp.array([10**6.5, 10**7.0, 10**7.5])
        age_weights = jnp.ones(3)
        state = ForwardState(
            wave=wave,
            sed_intrinsic=jnp.zeros(n_wave),
            derived=DerivedState(ssp_ages_yr=ssp_ages_yr, age_weights=age_weights),
        )
        common_params = {
            "met_logzsol": 0.0,
            "neb_logU": -3.0,
            "neb_logZ_gas": 0.0,
            "neb_fesc": 0.0,
            "neb_fesc_lya": 1.0,
            "neb_fdust_frac": 0.0,
            "neb_log_nH": 2.0,
            "neb_co": -0.36,
            "neb_dno": 0.0,
        }

        out_rad = comp.apply(state, {**common_params, "neb_hbfrac": 1.0})
        out_matter = comp.apply(state, {**common_params, "neb_hbfrac": 0.0})

        sed_rad = np.array(out_rad.derived["sed_nebular"])
        sed_matter = np.array(out_matter.derived["sed_nebular"])
        chex.assert_tree_all_finite(sed_rad)
        chex.assert_tree_all_finite(sed_matter)
        rel_diff = np.abs(sed_rad - sed_matter) / np.maximum(np.abs(sed_rad), 1e-300)
        assert np.max(rel_diff) > 1e-3, (
            "params['neb_hbfrac']=1.0 vs 0.0 gave the same NebularSEDComponent "
            "sed_nebular output -- the component-level threading "
            "(_BACKEND_OPTIONAL_PARAMS / _backend_accepted_params) is not "
            "wiring the value to the backend"
        )

        # The discrete line catalog is published through the same
        # common_kwargs splat (component.py's second predict_nebular_line_
        # luminosities call, for line_waves/line_lums) -- check it too, since
        # a threading bug could in principle hit one call site and not the
        # other.
        lums_rad = np.array(out_rad.derived["line_lums"])
        lums_matter = np.array(out_matter.derived["line_lums"])
        chex.assert_tree_all_finite(lums_rad)
        chex.assert_tree_all_finite(lums_matter)
        rel_diff_lines = np.abs(lums_rad - lums_matter) / np.maximum(np.abs(lums_rad), 1e-300)
        assert np.max(rel_diff_lines) > 1e-3, (
            "params['neb_hbfrac']=1.0 vs 0.0 gave the same published "
            "line_lums -- the discrete line-catalog call site did not "
            "receive the threaded neb_hbfrac value"
        )
