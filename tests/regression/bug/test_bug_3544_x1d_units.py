# SPDX-License-Identifier: BSD-3-Clause
"""``read_spectrum`` reads the flux unit from TUNIT, and the LSF from GRATING (#3544).

The reader assumed FLUX and FLUX_ERROR were in microjansky, so a pipeline x1d file
(Jy) came out 10**6 too faint, and a grating other than PRISM or G140M got no LSF
without a warning. The flux is converted through astropy's unit system from the
column's own TUNIT; a file with no TUNIT, or one astropy cannot read, is refused.
An unknown grating with no ``resolution=`` is refused too.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug

import dataclasses

from tengri import Spectroscopy
from tengri.io import GENERIC, JWST_NIRSPEC_PRISM, read_spectrum

N_PIX = 50
CGS_PER_JY = 1e-23
C_ANGSTROM_PER_S = 2.99792458e18
#: x1d files with an explicit grating that has no definition: the generic layout plus um.
X1D_GENERIC = dataclasses.replace(
    GENERIC, wave_unit="um", err_col="FLUX_ERROR", wave_col="WAVELENGTH"
)


def _write_x1d(path, *, flux, unit=None, grating="PRISM"):
    """Write a minimal x1d-style table with the given FLUX column unit (None omits TUNIT)."""
    from astropy.io import fits as pyfits

    wave_um = np.linspace(0.6, 5.3, N_PIX)
    err = np.full(N_PIX, 0.1 * np.abs(flux))
    cols = [
        pyfits.Column(name="WAVELENGTH", format="D", unit="um", array=wave_um),
        pyfits.Column(name="FLUX", format="D", unit=unit, array=np.full(N_PIX, flux)),
        pyfits.Column(name="FLUX_ERROR", format="D", unit=unit, array=err),
    ]
    tbhdu = pyfits.BinTableHDU.from_columns(cols)
    tbhdu.header["GRATING"] = grating
    pyfits.HDUList([pyfits.PrimaryHDU(), tbhdu]).writeto(path, overwrite=True)


def test_jy_column_is_read_as_jy(tmp_path):
    """A Jy column with FLUX=1e-7 is 1e-30 erg/s/cm2/Hz, not the 1e-36 a uJy reading gives."""
    path = str(tmp_path / "jy.fits")
    _write_x1d(path, flux=1e-7, unit="Jy")
    flux = read_spectrum(path, JWST_NIRSPEC_PRISM).flux
    np.testing.assert_allclose(np.asarray(flux), 1e-7 * CGS_PER_JY, rtol=1e-12)


def test_ujy_column_is_read_as_ujy(tmp_path):
    path = str(tmp_path / "ujy.fits")
    _write_x1d(path, flux=2.0, unit="uJy")
    flux = read_spectrum(path, JWST_NIRSPEC_PRISM).flux
    np.testing.assert_allclose(np.asarray(flux), 2.0e-29, rtol=1e-12)


def test_missing_tunit_is_refused(tmp_path):
    path = str(tmp_path / "no_unit.fits")
    _write_x1d(path, flux=1.0, unit=None)
    with pytest.raises(ValueError, match="TUNIT"):
        read_spectrum(path, JWST_NIRSPEC_PRISM)


def test_unknown_tunit_is_refused(tmp_path):
    path = str(tmp_path / "counts.fits")
    _write_x1d(path, flux=1.0, unit="ct/s")
    with pytest.raises(ValueError, match="ct/s"):
        read_spectrum(path, JWST_NIRSPEC_PRISM)


@pytest.mark.parametrize("grating", ["G395M", "G140H", "G235M", "UNKNOWN"])
def test_grating_without_a_definition_is_refused_by_the_prism_definition(tmp_path, grating):
    """A file on another grating never gets the PRISM resolution law."""
    path = str(tmp_path / f"{grating}.fits")
    _write_x1d(path, flux=1.0, unit="Jy", grating=grating)
    with pytest.raises(ValueError, match="expects GRATING"):
        read_spectrum(path, JWST_NIRSPEC_PRISM)


def test_unknown_grating_with_explicit_resolution_loads(tmp_path):
    path = str(tmp_path / "g395m.fits")
    _write_x1d(path, flux=1.0, unit="Jy", grating="G395M")
    rec = read_spectrum(path, X1D_GENERIC)
    spec = Spectroscopy(wave_obs=rec.wave, instrument=X1D_GENERIC, resolution=2700.0)
    assert spec.resolution == 2700.0
