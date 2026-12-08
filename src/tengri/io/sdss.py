# SPDX-License-Identifier: BSD-3-Clause
"""SDSS/BOSS/eBOSS spectrum reader."""

from __future__ import annotations

import numpy as np

from tengri.io.arrays import SpectrumTuple
from tengri.utils.wave_unit import convert_spectral_flux

#: SDSS spectra store FLUX in units of 1e-17 erg/s/cm^2/A when the file gives no TUNIT.
SDSS_DEFAULT_FLUX_UNIT = "1e-17 erg/(s cm2 Angstrom)"


def read_sdss(path: str) -> SpectrumTuple:
    """Read an SDSS/BOSS/eBOSS spectrum from a spec-lite FITS file.

    Converts log10(lambda) in vacuum to linear wavelength in Angstrom.
    Converts inverse variance (IVAR) to 1-sigma error. Flux and error are
    scaled to erg/s/cm^2/A by the FLUX column's TUNIT (for example
    ``1E-17 erg/(s cm2 Angstrom)``); a file that declares no unit is taken as
    the SDSS convention, 1e-17 erg/s/cm^2/A. Handles the
    standard FITS binary table layout used in SDSS DR7+ spec-lite files
    and spPlate spectra.

    Parameters
    ----------
    path : str
        Path to FITS file (e.g., spec-*.fits or spPlate-*.fits).

    Returns
    -------
    SpectrumTuple
        Tuple of (wave, flux, flux_err, meta) where meta includes
        'redshift' (if present in header), 'instrument' ('SDSS' or variant),
        and 'header_keys'.

    Raises
    ------
    ImportError
        If astropy is not installed.
    ValueError
        If expected SDSS columns are not found.

    Notes
    -----
    **JIT-compatible**: no, file I/O and astropy required.

    The SDSS spec-lite format uses LOGLAM (log10 of vacuum wavelength)
    and FLUX in 1e-17 erg/s/cm^2/A. IVAR is inverse variance (1/sigma^2) in
    the inverse square of that unit, so the error carries the same scale as
    the flux.

    Examples
    --------
    >>> spec = read_sdss("spec-1234-56789-0001.fits")
    >>> wave, flux, err, meta = spec
    >>> z = meta.get("redshift")
    """
    try:
        from astropy.io import fits
    except ImportError:
        raise ImportError("read_sdss requires astropy: pip install astropy") from None

    with fits.open(path) as hdul:
        data = hdul[1].data
        header = hdul[1].header
        columns = hdul[1].columns

    if data is None:
        raise ValueError("No data in primary extension")

    colnames = {name.upper(): name for name in data.dtype.names}

    if "LOGLAM" not in colnames:
        raise ValueError(
            f"LOGLAM column not found in SDSS file. Available columns: {list(data.dtype.names)}"
        )

    if "FLUX" not in colnames:
        raise ValueError(
            f"FLUX column not found in SDSS file. Available columns: {list(data.dtype.names)}"
        )

    import astropy.units as u

    loglam = np.asarray(data[colnames["LOGLAM"]], dtype=np.float64)
    wave = 10.0**loglam

    flux_unit = columns[colnames["FLUX"]].unit or SDSS_DEFAULT_FLUX_UNIT
    scale = convert_spectral_flux(
        np.ones_like(wave), flux_unit, wave, u.erg / u.s / u.cm**2 / u.AA
    )
    flux = np.asarray(data[colnames["FLUX"]], dtype=np.float64) * scale

    if "IVAR" in colnames:
        ivar = np.asarray(data[colnames["IVAR"]], dtype=np.float64)
        flux_err = np.where(ivar > 0, scale / np.sqrt(ivar), np.nan)
    else:
        flux_err = np.full_like(flux, np.nan)

    meta = {
        "instrument": "SDSS",
        "redshift": header.get("Z", None),
        "header_keys": dict(header),
    }

    return SpectrumTuple(wave, flux, flux_err, meta)
