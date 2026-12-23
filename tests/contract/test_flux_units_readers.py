# SPDX-License-Identifier: BSD-3-Clause
"""Flux units at the reader boundary and integer zero-point inputs (#3610).

SDSS spec files store FLUX in 1e-17 erg/s/cm^2/A. The SDSS reader must scale
it the way the DESI reader scales its declared BUNIT, so the same galaxy does
not differ by 1e17 between readers. ``apply_zeropoints`` must not truncate
integer flux arrays.
"""

from __future__ import annotations

import numpy as np
import pytest

from tengri.io import GENERIC, SDSS, read_spectrum
from tengri.preprocessing.zeropoints import ZeropointEntry, apply_zeropoints
from tests._desi_fixture import write_desi_coadd

pytestmark = pytest.mark.contract

C_ANGSTROM_PER_S = 2.99792458e18


def _fnu(flux_lambda, wave_aa):
    """F_nu [erg/s/cm^2/Hz] of an F_lambda [erg/s/cm^2/A] array."""
    return np.asarray(flux_lambda) * np.asarray(wave_aa) ** 2 / C_ANGSTROM_PER_S


SDSS_UNIT = "1E-17 erg/(s cm2 Angstrom)"
SDSS_LOGLAM = np.log10(np.array([4000.0, 5000.0, 6000.0]))
SDSS_FLUX = np.array([1.0, 2.0, 3.0])
SDSS_IVAR = np.array([4.0, 9.0, 16.0])


def _write_sdss(path, unit):
    """Write an SDSS-format binary table; ``unit=None`` omits TUNIT."""
    from astropy.io import fits

    cols = [
        fits.Column(name="LOGLAM", format="D", array=SDSS_LOGLAM),
        fits.Column(name="FLUX", format="D", array=SDSS_FLUX, unit=unit),
        fits.Column(name="IVAR", format="D", array=SDSS_IVAR),
    ]
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)])
    hdul.writeto(path, overwrite=True)
    return path


def _write_generic(path, unit):
    """Write a generic table with an ERROR column; ``unit=None`` omits TUNIT."""
    from astropy.io import fits

    cols = [
        fits.Column(name="WAVELENGTH", format="D", array=np.array([4000.0, 5000.0, 6000.0])),
        fits.Column(name="FLUX", format="D", array=SDSS_FLUX, unit=unit),
        fits.Column(name="ERROR", format="D", array=np.array([0.5, 0.25, 0.125])),
    ]
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)])
    hdul.writeto(path, overwrite=True)
    return path


class TestZeropointIntegerInput:
    """Integer flux and error arrays must come back as floats, not truncated."""

    def test_integer_flux_and_err_keep_fractional_part(self):
        entry = ZeropointEntry(
            survey="TEST",
            release="v1",
            filter_name="F150W",
            mag_offset=0.1,
            fractional_sys_err=0.0,
            source="test",
        )
        flux = np.array([100, 50])
        err = np.array([5, 3])

        flux_c, err_c = apply_zeropoints(flux, err, [entry, entry])

        factor = 10.0 ** (-0.4 * 0.1)
        assert np.issubdtype(flux_c.dtype, np.floating)
        assert np.issubdtype(err_c.dtype, np.floating)
        np.testing.assert_allclose(flux_c, np.array([100.0, 50.0]) * factor, rtol=1e-12)
        np.testing.assert_allclose(err_c, np.array([5.0, 3.0]) * factor, rtol=1e-12)


class TestSdssFluxUnits:
    """SDSS FLUX is 1e-17 erg/s/cm^2/A; IVAR is in the inverse square of that."""

    def test_declared_tunit_scales_flux_and_err(self, tmp_path):
        pytest.importorskip("astropy")
        rec = read_spectrum(str(_write_sdss(tmp_path / "spec.fits", SDSS_UNIT)), SDSS)
        wave = np.array([4000.0, 5000.0, 6000.0])

        np.testing.assert_allclose(rec.flux, _fnu(SDSS_FLUX * 1e-17, wave), rtol=1e-12)
        np.testing.assert_allclose(
            rec.sigma, _fnu((1.0 / np.sqrt(SDSS_IVAR)) * 1e-17, wave), rtol=1e-12
        )

    def test_absent_unit_still_applies_sdss_scale(self, tmp_path):
        pytest.importorskip("astropy")
        rec = read_spectrum(str(_write_sdss(tmp_path / "spec.fits", None)), SDSS)
        wave = np.array([4000.0, 5000.0, 6000.0])

        np.testing.assert_allclose(rec.flux, _fnu(SDSS_FLUX * 1e-17, wave), rtol=1e-12)
        np.testing.assert_allclose(
            rec.sigma, _fnu((1.0 / np.sqrt(SDSS_IVAR)) * 1e-17, wave), rtol=1e-12
        )


class TestGenericFitsUnits:
    """The generic definition applies the FLUX column's declared TUNIT, and only that."""

    def test_declared_tunit_is_applied(self, tmp_path):
        pytest.importorskip("astropy")
        rec = read_spectrum(str(_write_generic(tmp_path / "s.fits", SDSS_UNIT)), GENERIC)
        wave = np.array([4000.0, 5000.0, 6000.0])

        np.testing.assert_allclose(rec.flux, _fnu(SDSS_FLUX * 1e-17, wave), rtol=1e-12)
        np.testing.assert_allclose(
            rec.sigma, _fnu([0.5e-17, 0.25e-17, 0.125e-17], wave), rtol=1e-12
        )

    def test_declared_non_flux_unit_is_refused(self, tmp_path):
        pytest.importorskip("astropy")
        path = _write_generic(tmp_path / "s.fits", "ct/s")
        with pytest.raises(ValueError, match="Cannot convert flux units"):
            read_spectrum(str(path), GENERIC)

    def test_absent_tunit_is_refused(self, tmp_path):
        """No TUNIT and no fallback: the reader refuses rather than pass a unit-less flux."""
        pytest.importorskip("astropy")
        path = _write_generic(tmp_path / "s.fits", None)
        with pytest.raises(ValueError, match="declares no unit"):
            read_spectrum(str(path), GENERIC)


class TestDesiUnchanged:
    """The DESI BUNIT path scales flux exactly as before (now as F_nu)."""

    def test_desi_bunit_still_scales_flux(self, tmp_path):
        pytest.importorskip("astropy")
        path = tmp_path / "coadd.fits"
        built = write_desi_coadd(path)
        rec = read_spectrum(str(path), "desi", row=0)

        expected = _fnu(built["raw_flux"][0] * 1e-17, rec.wave)
        np.testing.assert_allclose(rec.flux, expected, rtol=1e-12, atol=0.0)
