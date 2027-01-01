# SPDX-License-Identifier: BSD-3-Clause
"""Synthetic FITS round-trips through ``read_spectrum`` and ``Spectroscopy(instrument=...)``.

Each test writes a small FITS file, reads it as F_nu and builds the spectroscopy the
instrument definition describes. No real data is needed.
"""

from __future__ import annotations

import dataclasses

import chex
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

from tengri.io import GENERIC, JWST_NIRSPEC_G140M, JWST_NIRSPEC_PRISM, read_spectrum
from tengri.observation.polynomial_calibration import PolynomialCalibration
from tengri.observation.spectroscopy import Spectroscopy


def _write_synthetic_x1d(path, grating="PRISM"):
    """Write a minimal JWST x1d-style FITS file (FLUX in uJy)."""
    from astropy.io import fits as pyfits

    n = 200
    wave_um = np.linspace(0.6, 5.3, n)
    flux_ujy = np.random.default_rng(42).uniform(0.5, 2.0, n)
    err_ujy = np.ones(n) * 0.1
    flux_ujy[10] = np.nan

    col_w = pyfits.Column(name="WAVELENGTH", format="D", array=wave_um)
    col_f = pyfits.Column(name="FLUX", format="D", unit="uJy", array=flux_ujy)
    col_e = pyfits.Column(name="FLUX_ERROR", format="D", unit="uJy", array=err_ujy)
    tbhdu = pyfits.BinTableHDU.from_columns([col_w, col_f, col_e])
    tbhdu.header["GRATING"] = grating

    primary = pyfits.PrimaryHDU()
    hdul = pyfits.HDUList([primary, tbhdu])
    hdul.writeto(path, overwrite=True)


def _write_generic_fits(path, unit="erg/(s cm2 Angstrom)"):
    """Write a generic FITS binary table spectrum with a declared flux unit."""
    from astropy.io import fits as pyfits

    n = 100
    wave_aa = np.linspace(4000.0, 9000.0, n)
    flux_cgs = np.random.default_rng(123).uniform(1e-18, 1e-17, n)
    err_cgs = np.ones(n) * 1e-19

    col_w = pyfits.Column(name="WAVE", format="D", array=wave_aa)
    col_f = pyfits.Column(name="FVAL", format="D", unit=unit, array=flux_cgs)
    col_e = pyfits.Column(name="FERR", format="D", unit=unit, array=err_cgs)
    tbhdu = pyfits.BinTableHDU.from_columns([col_w, col_f, col_e])

    primary = pyfits.PrimaryHDU()
    hdul = pyfits.HDUList([primary, tbhdu])
    hdul.writeto(path, overwrite=True)


GENERIC_COLUMNS = dataclasses.replace(GENERIC, wave_col="WAVE", flux_col="FVAL", err_col="FERR")


class TestJwstX1d:
    """JWST NIRSpec x1d files through the prism and G140M definitions."""

    def test_loads_prism(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath, grating="PRISM")
        rec = read_spectrum(fpath, JWST_NIRSPEC_PRISM)
        spec = Spectroscopy(wave_obs=rec.wave, instrument=JWST_NIRSPEC_PRISM)
        assert spec.n_pixels == 200
        chex.assert_shape(rec.flux, (200,))
        chex.assert_shape(rec.sigma, (200,))

    def test_wavelength_in_angstrom(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath)
        rec = read_spectrum(fpath, JWST_NIRSPEC_PRISM)
        assert float(rec.wave[0]) == pytest.approx(6000.0, rel=0.01)
        assert float(rec.wave[-1]) == pytest.approx(53000.0, rel=0.01)

    def test_flux_units_cgs(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath)
        rec = read_spectrum(fpath, JWST_NIRSPEC_PRISM)
        assert float(jnp.max(rec.flux)) < 1e-27

    def test_nan_masking(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath)
        rec = read_spectrum(fpath, JWST_NIRSPEC_PRISM)
        chex.assert_tree_all_finite(rec.flux)
        assert float(rec.sigma[10]) == jnp.inf
        assert float(rec.flux[10]) == 0.0

    def test_prism_resolution_comes_from_the_definition(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath, grating="PRISM")
        rec = read_spectrum(fpath, JWST_NIRSPEC_PRISM)
        spec = Spectroscopy(wave_obs=rec.wave, instrument=JWST_NIRSPEC_PRISM)
        assert spec.resolution is not None
        assert not isinstance(spec.resolution, (int, float))

    def test_g140m_resolution_comes_from_the_definition(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath, grating="G140M")
        rec = read_spectrum(fpath, JWST_NIRSPEC_G140M)
        spec = Spectroscopy(wave_obs=rec.wave, instrument=JWST_NIRSPEC_G140M)
        assert spec.resolution is not None

    def test_unknown_grating_is_refused(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath, grating="UNKNOWN")
        with pytest.raises(ValueError, match="expects GRATING"):
            read_spectrum(fpath, JWST_NIRSPEC_PRISM)

    def test_kwargs_forwarded(self, tmp_path):
        fpath = str(tmp_path / "test_x1d.fits")
        _write_synthetic_x1d(fpath)
        rec = read_spectrum(fpath, JWST_NIRSPEC_PRISM)
        calibration = PolynomialCalibration(order=2, prior_sigma=0.1)
        spec = Spectroscopy(
            wave_obs=rec.wave, instrument=JWST_NIRSPEC_PRISM, calibration=calibration
        )
        assert spec.calibration == calibration


class TestGenericColumns:
    """A generic column layout, declared by a replaced definition."""

    def test_loads_generic(self, tmp_path):
        fpath = str(tmp_path / "test_spec.fits")
        _write_generic_fits(fpath)
        rec = read_spectrum(fpath, GENERIC_COLUMNS)
        spec = Spectroscopy(wave_obs=rec.wave, instrument=GENERIC_COLUMNS, resolution=1000.0)
        assert spec.n_pixels == 100
        chex.assert_shape(rec.flux, (100,))

    def test_declared_unit_scales_the_flux(self, tmp_path):
        """A TUNIT of 1e-17 erg/(s cm2 A) gives 1e-17 times the F_lambda-in-cgs flux."""
        scaled_path = str(tmp_path / "scaled.fits")
        plain_path = str(tmp_path / "plain.fits")
        _write_generic_fits(scaled_path, unit="1e-17 erg/(s cm2 Angstrom)")
        _write_generic_fits(plain_path)
        scaled = read_spectrum(scaled_path, GENERIC_COLUMNS)
        plain = read_spectrum(plain_path, GENERIC_COLUMNS)
        np.testing.assert_allclose(
            np.asarray(scaled.flux), 1e-17 * np.asarray(plain.flux), rtol=1e-10
        )

    def test_resolution_passed_through(self, tmp_path):
        fpath = str(tmp_path / "test_spec.fits")
        _write_generic_fits(fpath)
        rec = read_spectrum(fpath, GENERIC_COLUMNS)
        spec = Spectroscopy(wave_obs=rec.wave, instrument=GENERIC_COLUMNS, resolution=2500.0)
        assert spec.resolution == 2500.0
