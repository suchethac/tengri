# SPDX-License-Identifier: BSD-3-Clause
"""DESI spectrum reader: per-camera grids, fluxes, and resolution matrices.

DESI delivers each target as three independently-extracted camera spectra
(b/r/z), each on its own wavelength grid and each with its own resolution
operator stored as a ``(n_diag, n_pix)`` band array (Bolton & Schlegel 2010
[1]_; Guy et al. 2023 [2]_). The cameras **overlap** in wavelength, so merging
them into one sorted grid interleaves pixels whose line-spread functions differ
and destroys the per-pixel correspondence the resolution operator requires.
This module therefore keeps the cameras separate
(:func:`tengri.io.read_spectrum`) and concatenates them in *camera order*; never
sorted: so a block-diagonal operator
(:func:`~tengri.observation.banded.block_diagonal_bands`) describes the result
exactly.

References
----------
.. [1] Bolton, A. S. & Schlegel, D. J. 2010, "Spectro-Perfectionism: An
       Algorithmic Framework for Photon Noise-Limited Extraction of Optical
       Fiber Spectroscopy", PASP, 122, 248, arXiv:0911.2689,
       DOI 10.1086/651008.
.. [2] Guy, J. et al. 2023, "The Spectroscopic Data Processing Pipeline for the
       Dark Energy Spectroscopic Instrument", AJ, 165, 144, arXiv:2209.14482,
       DOI 10.3847/1538-3881/acb212.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from tengri.utils.wave_unit import convert_spectral_flux

#: DESI camera names, in the order their grids are concatenated.
DESI_CAMERAS: tuple[str, ...] = ("B", "R", "Z")


class DesiCamera(NamedTuple):
    """One DESI camera's extracted spectrum for a single target.

    Attributes
    ----------
    name : str
        Camera name, one of ``"B"``, ``"R"``, ``"Z"``.
    wave : ndarray, shape (n_pix,)
        Observed-frame vacuum wavelength [Angstrom].
    flux : ndarray, shape (n_pix,)
        Observed flux [erg/s/cm^2/A], already scaled by the ``BUNIT`` the file
        declares.
    flux_err : ndarray, shape (n_pix,)
        1-sigma flux error [erg/s/cm^2/A]; ``NaN`` where ``ivar <= 0``.
    ivar : ndarray, shape (n_pix,)
        Inverse variance in the file's native units.
    mask : ndarray, shape (n_pix,) or None
        Pixel mask, or ``None`` when the file ships no ``_MASK`` HDU.
    resolution : ndarray, shape (n_diag, n_pix) or None
        Resolution band array in desispec ``dia_matrix`` storage, or ``None``
        when the file ships no ``_RESOLUTION`` HDU.
    """

    name: str
    wave: Any
    flux: Any
    flux_err: Any
    ivar: Any
    mask: Any
    resolution: Any


def _import_fits():
    """Import ``astropy.io.fits`` with install guidance on failure."""
    try:
        from astropy.io import fits
    except ImportError:
        raise ImportError("DESI spectra require astropy: pip install astropy") from None
    return fits


def desi_resolution_offsets(n_diag: int) -> np.ndarray:
    """Diagonal offsets desispec uses for an ``n_diag``-band resolution matrix.

    ``desispec.resolution.Resolution`` defaults to descending offsets
    ``[+n_diag//2, ..., -n_diag//2]`` (Guy et al. 2023 [2]_).

    Parameters
    ----------
    n_diag : int
        Number of stored diagonals (odd).

    Returns
    -------
    ndarray, shape (n_diag,)
        Integer offsets in desispec order.

    References
    ----------
    .. [2] Guy, J. et al. 2023, AJ, 165, 144, arXiv:2209.14482.
    """
    half = int(n_diag) // 2
    return np.arange(half, -half - 1, -1)


def _native(array: np.ndarray) -> np.ndarray:
    """Return ``array`` in native byte order.

    FITS stores big-endian by specification, so astropy hands back ``>f8``.
    JAX refuses any non-native dtype, so every array that can reach a
    :class:`~tengri.observation.banded.BandedMatrix` must be byte-swapped here.
    """
    array = np.asarray(array)
    if array.dtype.byteorder not in ("=", "|"):
        return array.astype(array.dtype.newbyteorder("="))
    return array


def _row_of(array: np.ndarray, row: int, n_pix: int, *, what: str = "spectrum") -> np.ndarray:
    """Select one target's row, tolerating the 1-D single-spectrum layout.

    Raises rather than silently returning the wrong target: a row index a file
    cannot satisfy is a caller error, and returning row 0 for ``row=2`` would
    look like a successful read of the wrong object.
    """
    array = np.asarray(array)
    if array.ndim == 1:
        if row != 0:
            raise ValueError(
                f"row={row} requested but this file holds a single {what} "
                "(the array has no target axis)"
            )
        return array
    if array.shape[-1] != n_pix and array.shape[0] == n_pix:
        # (n_pix, ...) rather than (n_spec, n_pix): no target axis to select.
        return array
    if not 0 <= row < array.shape[0]:
        raise ValueError(f"row={row} is out of range: this file holds {array.shape[0]} spectra")
    return array[row]


def _resolve_row(hdul, targetid: int | None, row: int) -> int:
    """Map a TARGETID onto its FIBERMAP row index."""
    if targetid is None:
        return int(row)
    names = [hdu.name.upper() if hdu.name else "" for hdu in hdul]
    if "FIBERMAP" not in names:
        raise ValueError(
            f"targetid={targetid} requested but the file has no FIBERMAP HDU. "
            f"Available HDUs: {names}. Pass row=<int> to select by index instead."
        )
    fibermap = hdul[names.index("FIBERMAP")].data
    if fibermap is None or "TARGETID" not in (fibermap.dtype.names or ()):
        raise ValueError("FIBERMAP HDU carries no TARGETID column")
    matches = np.flatnonzero(np.asarray(fibermap["TARGETID"]) == targetid)
    if matches.size == 0:
        raise ValueError(f"targetid={targetid} not present in FIBERMAP")
    return int(matches[0])


def _hdu_array(hdul, names: list[str], key: str) -> np.ndarray | None:
    """Fetch an HDU's data by name, or ``None`` when absent."""
    if key not in names:
        return None
    data = hdul[names.index(key)].data
    return None if data is None else np.asarray(data)


def _flux_scale(unit, wave: np.ndarray, source: str) -> np.ndarray:
    """Per-pixel factor taking a flux column in ``unit`` to erg/s/cm^2/A.

    Raises
    ------
    ValueError
        If the file declares no unit and the definition gives no fallback.
    """
    import astropy.units as u

    if not unit:
        raise ValueError(
            f"DESI flux declares no unit ({source} missing) and the instrument "
            "definition gives no fallback flux_unit"
        )
    return convert_spectral_flux(np.ones_like(wave), unit, wave, u.erg / u.s / u.cm**2 / u.AA)


def _read_camera(
    hdul, names: list[str], cam: str, row: int, *, default_unit: str | None = None
) -> DesiCamera | None:
    """Read one camera's wavelength/flux/ivar/mask/resolution for one target."""
    fits = _import_fits()
    wave_key = f"{cam}_WAVELENGTH"
    if wave_key not in names:
        return None
    wave_hdu = hdul[names.index(wave_key)]

    # Column-table layout (``WAVELENGTH``/``FLUX``/``IVAR`` inside one BinTable).
    if isinstance(wave_hdu, fits.BinTableHDU) and wave_hdu.data.dtype.names:
        cols = wave_hdu.data.dtype.names
        wname = "WAVELENGTH" if "WAVELENGTH" in cols else wave_key
        wave = np.asarray(wave_hdu.data[wname], dtype=np.float64)
        n_pix = wave.shape[0]
        fname = "FLUX" if "FLUX" in cols else f"{cam}_FLUX"
        flux = _row_of(wave_hdu.data[fname], row, n_pix).astype(np.float64)
        iname = "IVAR" if "IVAR" in cols else f"{cam}_IVAR"
        ivar = (
            _row_of(wave_hdu.data[iname], row, n_pix).astype(np.float64) if iname in cols else None
        )
        scale = _flux_scale(wave_hdu.columns[fname].unit or default_unit, wave, f"{fname} TUNIT")
        mask = resolution = None
    else:
        wave = np.asarray(wave_hdu.data, dtype=np.float64).ravel()
        n_pix = wave.shape[0]
        flux_hdu = hdul[names.index(f"{cam}_FLUX")]
        flux = _row_of(flux_hdu.data, row, n_pix).astype(np.float64)
        scale = _flux_scale(flux_hdu.header.get("BUNIT") or default_unit, wave, "BUNIT")
        raw_ivar = _hdu_array(hdul, names, f"{cam}_IVAR")
        ivar = None if raw_ivar is None else _row_of(raw_ivar, row, n_pix).astype(np.float64)
        raw_mask = _hdu_array(hdul, names, f"{cam}_MASK")
        mask = None if raw_mask is None else _native(_row_of(raw_mask, row, n_pix))
        raw_res = _hdu_array(hdul, names, f"{cam}_RESOLUTION")
        # (n_spec, n_diag, n_pix) for a coadd; (n_diag, n_pix) for one spectrum.
        resolution = (
            None
            if raw_res is None
            else (raw_res[row] if raw_res.ndim == 3 else raw_res).astype(np.float64)
        )

    flux = flux * scale
    if ivar is None:
        flux_err = np.full_like(flux, np.nan)
        ivar = np.zeros_like(flux)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            flux_err = np.where(ivar > 0, scale / np.sqrt(ivar), np.nan)
    return DesiCamera(cam, wave, flux, flux_err, ivar, mask, resolution)


def _read_cameras(
    path: str,
    *,
    targetid: int | None = None,
    row: int = 0,
    cameras: tuple[str, ...] = DESI_CAMERAS,
    default_unit: str | None = None,
) -> tuple[tuple[DesiCamera, ...], object]:
    """Read a DESI coadd's per-camera spectra for one target.

    Internal: the public entry point is :func:`tengri.io.read_spectrum` with the
    ``"desi"`` definition.


    Each camera is returned on its own wavelength grid with its own resolution
    band array, because the b/r/z grids overlap and a merged grid admits no
    single per-pixel resolution operator (Guy et al. 2023 [2]_).

    Parameters
    ----------
    path : str
        Path to a DESI FITS file (``coadd-*.fits``, ``spectra-*.fits``).
    targetid : int, optional
        Select the target by ``FIBERMAP`` TARGETID. Mutually exclusive with
        ``row`` in intent; when given, ``row`` is ignored.
    row : int, optional
        Zero-based spectrum index when ``targetid`` is not given. Default 0.
    cameras : tuple of str, optional
        Camera names to read, in concatenation order. Default ``("B", "R", "Z")``.

    Returns
    -------
    tuple of DesiCamera
        One entry per camera actually present in the file, in the requested
        order.

    Raises
    ------
    ImportError
        If astropy is not installed.
    ValueError
        If no requested camera is present, or ``targetid`` cannot be resolved.

    Notes
    -----
    **JIT-compatible**: no, file I/O.

    Fluxes are scaled by the ``BUNIT`` the FLUX HDU declares (DESI ships
    ``10**-17 erg/(s cm2 Angstrom)``), so the returned arrays are in
    erg/s/cm^2/A. A file that declares no ``BUNIT`` is refused unless a fallback unit is given.

    References
    ----------
    .. [2] Guy, J. et al. 2023, AJ, 165, 144, arXiv:2209.14482.

    Notes on the example: use ``read_spectrum(path, "desi", targetid=...)``; this
    private helper returns the per-camera records it is built from.
    """
    fits = _import_fits()
    with fits.open(path) as hdul:
        names = [hdu.name.upper() if hdu.name else f"HDU{i}" for i, hdu in enumerate(hdul)]
        index = _resolve_row(hdul, targetid, row)
        primary_header = hdul[0].header
        out = [
            _read_camera(hdul, names, cam.upper(), index, default_unit=default_unit)
            for cam in cameras
        ]
    found = tuple(cam for cam in out if cam is not None)
    if not found:
        raise ValueError(
            f"No per-camera wavelength HDUs among {[f'{c}_WAVELENGTH' for c in cameras]}. "
            f"Available HDUs: {names}"
        )
    return found, primary_header


def desi_resolution_matrix(cameras: tuple[DesiCamera, ...]):
    """Block-diagonal resolution operator over the concatenated camera grids.

    Parameters
    ----------
    cameras : tuple of DesiCamera
        Cameras in the same order their grids are concatenated.

    Returns
    -------
    BandedMatrix
        Operator of width ``sum(n_pix)``, block diagonal by camera.

    Raises
    ------
    ValueError
        If any camera carries no resolution data; a partial operator would
        silently apply no LSF to the cameras that lack one.

    Notes
    -----
    Build-time helper. See
    :func:`~tengri.observation.banded.block_diagonal_bands`.
    """
    from tengri.observation.banded import block_diagonal_bands, resolution_bands_from_desi

    missing = [cam.name for cam in cameras if cam.resolution is None]
    if missing:
        raise ValueError(
            f"cameras {missing} carry no _RESOLUTION HDU, so a block-diagonal operator "
            "would leave them unconvolved. Read a file with resolution data, or build a "
            "Gaussian operator per camera with "
            "tengri.observation.banded.gaussian_resolution_bands."
        )
    blocks = [
        resolution_bands_from_desi(
            np.asarray(cam.resolution),
            desi_resolution_offsets(np.asarray(cam.resolution).shape[0]),
        )
        for cam in cameras
    ]
    return block_diagonal_bands(blocks)


_RETIRED_NAMES = frozenset({"read_desi", "read_desi_cameras", "desi_spectroscopy"})


def __getattr__(name: str):
    if name in _RETIRED_NAMES:
        from tengri.io.instruments import retired_name_message

        raise AttributeError(retired_name_message(f"tengri.io.desi.{name}"))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
