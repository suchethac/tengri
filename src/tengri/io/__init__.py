# SPDX-License-Identifier: BSD-3-Clause
"""I/O primitives: one spectrum reader and the catalog loader.

:func:`read_spectrum` returns an F_nu record (``wave`` [Angstrom, vacuum],
``flux`` and ``sigma`` [erg/s/cm^2/Hz], ``meta``) for an instrument named by an
:class:`InstrumentDefinition`. Pass the same definition to
:class:`~tengri.observation.spectroscopy.Spectroscopy` as ``instrument=``.

Optional dependencies (astropy, specutils, requests) are imported lazily: a
missing dependency produces a clear ImportError with install guidance.
"""

from __future__ import annotations

from tengri.io.catalog import CANDELS_TO_TENGRI, CIGALE_TO_TENGRI, load_catalog
from tengri.io.desi import DesiCamera, desi_resolution_matrix
from tengri.io.instruments import (
    DESI,
    GENERIC,
    JWST_NIRSPEC_G140M,
    JWST_NIRSPEC_PRISM,
    SDSS,
    InstrumentDefinition,
    SpectrumData,
    get_instrument,
    read_spectrum,
    registered_instruments,
    retired_name_message,
)

__all__ = [
    "CANDELS_TO_TENGRI",
    "CIGALE_TO_TENGRI",
    "DESI",
    "GENERIC",
    "JWST_NIRSPEC_G140M",
    "JWST_NIRSPEC_PRISM",
    "SDSS",
    "DesiCamera",
    "InstrumentDefinition",
    "SpectrumData",
    "desi_resolution_matrix",
    "get_instrument",
    "load_catalog",
    "read_spectrum",
    "registered_instruments",
]

#: Removed reader names; each raises naming ``read_spectrum`` and ``Spectroscopy``.
_REMOVED_NAMES = frozenset(
    {
        "SpectrumTuple",
        "from_spectrum1d",
        "read_desi",
        "read_desi_cameras",
        "read_generic_fits_spectrum",
        "read_sdss",
        "desi_spectroscopy",
    }
)


def __getattr__(name: str):
    if name in _REMOVED_NAMES:
        raise AttributeError(retired_name_message(f"tengri.io.{name}"))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
