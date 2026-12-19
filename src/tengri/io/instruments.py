# SPDX-License-Identifier: BSD-3-Clause
"""One spectrum reader: instrument definitions and :func:`read_spectrum`.

An :class:`InstrumentDefinition` is data. It names the columns that hold the
wavelength, flux and error, the units the file must declare, and how the
instrument states its resolution. :func:`read_spectrum` turns a file (or a
specutils ``Spectrum1D``) into the F_nu record that ``Data`` and
``Spectroscopy`` consume. Every flux is converted from the unit its own column
declares (TUNIT or BUNIT), never from a unit assumed in the reader.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from tengri.utils.wave_unit import convert_spectral_flux

_LAYOUTS = ("table", "desi_cameras")


class SpectrumData(NamedTuple):
    """F_nu spectrum ready for ``Data(spectrum=(flux, sigma))``.

    Attributes
    ----------
    wave : ndarray, shape (n_pix,)
        Vacuum wavelength [Angstrom], in file order.
    flux : ndarray, shape (n_pix,)
        Observed flux density [erg/s/cm^2/Hz]. Masked pixels are 0.
    sigma : ndarray, shape (n_pix,)
        1-sigma error [erg/s/cm^2/Hz]. Masked pixels are ``inf``, which removes
        them from the likelihood.
    meta : dict
        ``instrument``, ``redshift`` (header ``Z`` or None), ``header_keys``, and
        for DESI the per-camera layout and ``resolution_matrix``.
    """

    wave: Any
    flux: Any
    sigma: Any
    meta: dict


@dataclasses.dataclass(frozen=True)
class InstrumentDefinition:
    """Column layout, units and resolution of one spectrograph.

    Parameters
    ----------
    name : str
        Registry key, for example ``"sdss"``.
    meta_instrument : str or None
        Value of ``meta["instrument"]``. None takes the file's ``INSTRUME``.
    layout : {"table", "desi_cameras"}
        ``"table"`` reads one binary-table HDU. ``"desi_cameras"`` reads the b/r/z
        camera HDUs of a DESI coadd, concatenated in camera order.
    hdu : int or str
        HDU holding the table (``"table"`` layout).
    wave_col, wave_unit, wave_log10
        Wavelength column, its astropy unit, and whether the column is log10 of
        wavelength (SDSS ``LOGLAM``).
    flux_col, flux_unit
        Flux column. ``flux_unit`` is a fallback used only when the file's column
        (TUNIT or BUNIT) declares none. None means no fallback: a unit-less column
        is refused.
    err_col, ivar_col
        Error column, or inverse-variance column (takes precedence). At least one
        must be set for the ``"table"`` layout.
    grating : str or None
        Required ``GRATING`` header value; a file that names another grating, or
        none, is refused rather than given this instrument's resolution.
    resolution : float or None
        Constant spectral resolution R.
    resolution_law : callable or None
        ``R = law(wave_angstrom)``, for a wavelength-dependent R.
    resolution_from_file : bool
        True when the resolution operator ships in the file (DESI). Such a
        spectrograph needs ``resolution_matrix=`` on :class:`Spectroscopy`.
    overlapping_cameras : bool
        True when the grid concatenates cameras that overlap in wavelength. A
        flux-conserving ``resample`` is then refused by :class:`Spectroscopy`.

    Notes
    -----
    Definitions are plain data. A new spectrograph is one registered instance,
    or a ``dataclasses.replace`` of an existing one for a generic file layout.
    """

    name: str
    meta_instrument: str | None = None
    layout: str = "table"
    hdu: int | str = 1
    wave_col: str = "WAVELENGTH"
    wave_unit: str = "AA"
    wave_log10: bool = False
    flux_col: str = "FLUX"
    flux_unit: str | None = None
    err_col: str | None = None
    ivar_col: str | None = None
    grating: str | None = None
    resolution: float | None = None
    resolution_law: Callable[[np.ndarray], Any] | None = None
    resolution_from_file: bool = False
    overlapping_cameras: bool = False

    def __post_init__(self) -> None:
        if self.layout not in _LAYOUTS:
            raise ValueError(f"layout must be one of {_LAYOUTS}, got {self.layout!r}")
        if self.layout == "table" and self.err_col is None and self.ivar_col is None:
            raise ValueError(f"instrument {self.name!r} needs an err_col or an ivar_col")
        if self.resolution is not None and self.resolution_law is not None:
            raise ValueError(f"instrument {self.name!r}: give a constant R or a law, not both")

    def resolution_for(self, wave_aa: np.ndarray) -> Any:
        """Resolution R on ``wave_aa`` [Angstrom], or None when undefined."""
        if self.resolution_law is not None:
            return self.resolution_law(wave_aa)
        return self.resolution


def _prism_law(wave_aa):
    from tengri.observation.spectrum import nirspec_prism_resolution

    return nirspec_prism_resolution(np.asarray(wave_aa) / 1e4)


def _g140m_law(wave_aa):
    from tengri.observation.spectrum import nirspec_g140m_resolution

    return nirspec_g140m_resolution(np.asarray(wave_aa) / 1e4)


_REGISTRY: dict[str, InstrumentDefinition] = {}


def _define(defn: InstrumentDefinition) -> InstrumentDefinition:
    _REGISTRY[defn.name] = defn
    return defn


SDSS = _define(
    InstrumentDefinition(
        name="sdss",
        meta_instrument="SDSS",
        wave_col="LOGLAM",
        wave_log10=True,
        flux_col="FLUX",
        flux_unit="1e-17 erg/(s cm2 Angstrom)",
        ivar_col="IVAR",
    )
)
DESI = _define(
    InstrumentDefinition(
        name="desi",
        meta_instrument="DESI",
        layout="desi_cameras",
        resolution_from_file=True,
        overlapping_cameras=True,
    )
)
JWST_NIRSPEC_PRISM = _define(
    InstrumentDefinition(
        name="jwst_nirspec_prism",
        meta_instrument="NIRSpec",
        wave_col="WAVELENGTH",
        wave_unit="um",
        flux_col="FLUX",
        err_col="FLUX_ERROR",
        grating="PRISM",
        resolution_law=_prism_law,
    )
)
JWST_NIRSPEC_G140M = _define(
    InstrumentDefinition(
        name="jwst_nirspec_g140m",
        meta_instrument="NIRSpec",
        wave_col="WAVELENGTH",
        wave_unit="um",
        flux_col="FLUX",
        err_col="FLUX_ERROR",
        grating="G140M",
        resolution_law=_g140m_law,
    )
)
GENERIC = _define(
    InstrumentDefinition(
        name="generic",
        wave_col="WAVELENGTH",
        wave_unit="AA",
        flux_col="FLUX",
        err_col="ERROR",
    )
)


def registered_instruments() -> tuple[str, ...]:
    """Names of every registered instrument definition, sorted."""
    return tuple(sorted(_REGISTRY))


def get_instrument(instrument: InstrumentDefinition | str) -> InstrumentDefinition:
    """Resolve a definition object or a registered name.

    Raises
    ------
    ValueError
        If ``instrument`` is an unknown name.
    """
    if isinstance(instrument, InstrumentDefinition):
        return instrument
    try:
        return _REGISTRY[instrument]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown instrument {instrument!r}; registered: {registered_instruments()}"
        ) from None


def retired_name_message(old: str) -> str:
    """Error text for a removed spectrum reader or factory."""
    return (
        f"{old} was removed in D5. Use tengri.io.read_spectrum(path, instrument=...) "
        "plus Spectroscopy(instrument=...); the instruments are the registered "
        f"definitions {registered_instruments()}."
    )


def read_spectrum(
    source: Any,
    instrument: InstrumentDefinition | str | None = None,
    *,
    row: int = 0,
    targetid: int | None = None,
) -> SpectrumData:
    """Read a spectrum as F_nu, ready for ``Data`` and ``Spectroscopy``.

    Parameters
    ----------
    source : str, os.PathLike or specutils.Spectrum1D
        A FITS path, or an in-memory ``Spectrum1D``.
    instrument : InstrumentDefinition or str, optional
        Required for a path; a registered name or a definition object. Not used
        for a ``Spectrum1D``, whose units travel with the object.
    row : int, optional
        Target index for the DESI layout. Other layouts refuse a non-zero value.
    targetid : int, optional
        Select a DESI target by FIBERMAP TARGETID instead of ``row``.

    Returns
    -------
    SpectrumData
        ``(wave [A], flux [erg/s/cm^2/Hz], sigma [erg/s/cm^2/Hz], meta)``.

    Raises
    ------
    ImportError
        If astropy is missing.
    ValueError
        For a missing column or unit, a grating mismatch, or a bad row.

    Notes
    -----
    **JIT-compatible**: no; file I/O and astropy.

    A pixel with a non-finite flux or error, or a non-positive error, is masked:
    flux 0, sigma ``inf``.
    """
    if not isinstance(source, (str, os.PathLike)):
        return _from_spectrum1d(source)
    if instrument is None:
        raise ValueError("read_spectrum(path) needs instrument=<definition or registered name>")
    defn = get_instrument(instrument)
    if defn.layout == "desi_cameras":
        return _read_desi(source, defn, row=row, targetid=targetid)
    if row != 0 or targetid is not None:
        raise ValueError(f"instrument {defn.name!r} is a single-spectrum table; no row/targetid")
    return _read_table(source, defn)


def _import_fits():
    try:
        from astropy.io import fits
    except ImportError:
        raise ImportError("read_spectrum requires astropy: pip install astropy") from None
    return fits


def _f_nu():
    import astropy.units as u

    return u.erg / u.s / u.cm**2 / u.Hz


def _mask_invalid(flux: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bad = ~(np.isfinite(flux) & np.isfinite(sigma) & (sigma > 0.0))
    return np.where(bad, 0.0, flux), np.where(bad, np.inf, sigma)


def _to_fnu(flux, sigma, unit, wave_aa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a flux and its error from ``unit`` to F_nu, then mask invalid pixels."""
    flux_fnu = convert_spectral_flux(np.asarray(flux, float), unit, wave_aa, _f_nu())
    sigma_fnu = convert_spectral_flux(np.asarray(sigma, float), unit, wave_aa, _f_nu())
    return _mask_invalid(np.asarray(flux_fnu, float), np.asarray(sigma_fnu, float))


def _column(data, names: tuple, name: str) -> np.ndarray:
    if name not in names:
        raise ValueError(f"column {name!r} not found. Available: {list(names)}")
    return np.asarray(data[name], dtype=np.float64)


def _flux_unit(declared, defn: InstrumentDefinition):
    unit = declared or defn.flux_unit
    if not unit:
        raise ValueError(
            f"flux column {defn.flux_col!r} declares no unit (TUNIT) and instrument "
            f"{defn.name!r} gives no fallback flux_unit"
        )
    return unit


def _check_grating(defn: InstrumentDefinition, header, primary) -> None:
    if defn.grating is None:
        return
    grating = str(header.get("GRATING", primary.get("GRATING", ""))).upper()
    if defn.grating not in grating:
        raise ValueError(
            f"instrument {defn.name!r} expects GRATING containing {defn.grating!r}; "
            f"the file says {grating!r} (or nothing). Pick the matching definition or "
            "give Spectroscopy an explicit resolution=."
        )


def _unit_to_aa(unit: str) -> float:
    import astropy.units as u

    return float((1.0 * u.Unit(unit)).to_value(u.AA))


def _read_table(path: str, defn: InstrumentDefinition) -> SpectrumData:
    fits = _import_fits()
    with fits.open(path) as hdul:
        hdu = hdul[defn.hdu]
        data = hdu.data
        if data is None:
            raise ValueError(f"HDU {defn.hdu!r} of {path} holds no table")
        names = tuple(data.dtype.names or ())
        declared = hdu.columns[defn.flux_col].unit if defn.flux_col in names else None
        header = dict(hdu.header)
        primary = dict(hdul[0].header)
        wave_raw = _column(data, names, defn.wave_col)
        flux = _column(data, names, defn.flux_col)
        if defn.ivar_col is not None:
            ivar = _column(data, names, defn.ivar_col)
            with np.errstate(divide="ignore", invalid="ignore"):
                sigma = np.where(ivar > 0.0, 1.0 / np.sqrt(ivar), np.inf)
        else:
            sigma = _column(data, names, defn.err_col)
    _check_grating(defn, header, primary)
    wave = 10.0**wave_raw if defn.wave_log10 else wave_raw * _unit_to_aa(defn.wave_unit)
    flux, sigma = _to_fnu(flux, sigma, _flux_unit(declared, defn), wave)
    meta = {
        "instrument": defn.meta_instrument or header.get("INSTRUME", "unknown"),
        "redshift": header.get("Z", primary.get("Z")),
        "header_keys": header,
    }
    return SpectrumData(wave, flux, sigma, meta)


def _read_desi(path: str, defn: InstrumentDefinition, *, row: int, targetid) -> SpectrumData:
    from tengri.io.desi import _read_cameras, desi_resolution_matrix

    cameras, primary = _read_cameras(path, targetid=targetid, row=row, default_unit=defn.flux_unit)
    wave = np.concatenate([np.asarray(cam.wave) for cam in cameras])
    flux_flam = np.concatenate([np.asarray(cam.flux) for cam in cameras])
    err_flam = np.concatenate([np.asarray(cam.flux_err) for cam in cameras])
    flux, sigma = _to_fnu(flux_flam, err_flam, "erg/(s cm2 Angstrom)", wave)
    resolutions = tuple(cam.resolution for cam in cameras)
    matrix = None
    if all(res is not None for res in resolutions):
        matrix = desi_resolution_matrix(cameras)
    segment_sizes = tuple(int(np.asarray(cam.wave).shape[0]) for cam in cameras)
    meta = {
        "instrument": defn.meta_instrument,
        "redshift": primary.get("Z", None),
        "header_keys": dict(primary),
        "cameras": tuple(cam.name for cam in cameras),
        "n_pix_per_camera": segment_sizes,
        "wave_obs_segment_sizes": segment_sizes,
        "resolution": resolutions,
        "resolution_matrix": matrix,
    }
    return SpectrumData(wave, flux, sigma, meta)


def _from_spectrum1d(sp: Any) -> SpectrumData:
    """Convert a specutils ``Spectrum1D`` (duck-typed) to the F_nu record."""
    import astropy.units as u

    axis = getattr(sp, "spectral_axis", None)
    if axis is None:
        axis = getattr(sp, "wavelength", None)
    flux = getattr(sp, "flux", None)
    unc = getattr(sp, "uncertainty", None)
    if axis is None or flux is None:
        raise TypeError("read_spectrum needs a path or a Spectrum1D with spectral_axis and flux")
    if unc is None or getattr(unc, "array", None) is None:
        raise ValueError("Spectrum1D has no uncertainty; the F_nu record needs an error")
    wave = np.asarray(axis.to_value(u.AA, equivalencies=u.spectral()), dtype=np.float64)
    arr = np.asarray(unc.array, dtype=np.float64)
    if getattr(unc, "uncertainty_type", "std") == "ivar":
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = np.where(arr > 0.0, 1.0 / np.sqrt(arr), np.inf)
    flux_fnu, sigma = _to_fnu(flux.value, arr, flux.unit, wave)
    meta = dict(sp.meta) if getattr(sp, "meta", None) else {}
    meta.setdefault("instrument", "specutils")
    meta.setdefault("redshift", None)
    return SpectrumData(wave, flux_fnu, sigma, meta)
