# SPDX-License-Identifier: BSD-3-Clause
"""Zero-point corrections for photometric fluxes.

tengri ships no survey zero-point table: pass your own ``ZeropointEntry``
entries, one per filter, to ``apply_zeropoints``.

Each entry holds a magnitude offset (mag) and a fractional systematic
(dimensionless), applied as:
    factor = 10**(-0.4 * mag_offset)
    flux_corrected = flux * factor
    err_corrected = sqrt((err * factor)**2 + (fractional_sys_err * flux_corrected)**2)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class ZeropointEntry:
    """Zero-point correction for a single filter in a survey/release.

    Parameters
    ----------
    survey : str
        Survey name (e.g., "JADES", "CEERS", "COSMOS-Web").
    release : str
        Data release identifier (e.g., "DR5", "v1").
    filter_name : str
        Filter identifier (e.g., "F150W", "F277W").
    mag_offset : float, optional
        AB magnitude offset to ADD to the data. Default 0.0.
    fractional_sys_err : float, optional
        Fractional multiplicative systematic error floor.
        Added in quadrature to reported flux uncertainty. Default 0.0.
    source : str, optional
        Citation string or URL describing the origin of these values.
        Default "".

    Notes
    -----
    The `frozen=True` parameter makes this dataclass immutable, preventing
    accidental mutations of registry entries.
    """

    survey: str
    release: str
    filter_name: str
    mag_offset: float = 0.0
    fractional_sys_err: float = 0.0
    source: str = ""


def apply_zeropoints(
    flux: NDArray,
    flux_err: NDArray,
    entries: list[ZeropointEntry],
) -> tuple[NDArray, NDArray]:
    """Apply magnitude offsets and add systematic error floors.

    For each entry:
        1. Apply magnitude offset: flux_corrected = flux * 10^(-0.4 * mag_offset)
        2. Scale error by same factor: err_scaled = err * 10^(-0.4 * mag_offset)
        3. Add systematic floor in quadrature:
           err_corrected = sqrt(err_scaled^2 + (fractional_sys_err * flux_corrected)^2)

    Parameters
    ----------
    flux : ndarray, shape (n_filters,) or (n_sources, n_filters)
        Flux array in original units (e.g., microjansky).
    flux_err : ndarray, same shape as flux
        Flux uncertainty array.
    entries : list of ZeropointEntry
        Zero-point entries to apply, one per filter. Must have length
        matching flux.shape[-1].

    Returns
    -------
    flux_corrected : ndarray, same shape as flux
        Flux after magnitude offset corrections.
    err_corrected : ndarray, same shape as flux_err
        Error after magnitude offset and systematic floor additions.

    Raises
    ------
    ValueError
        If the number of entries does not match the number of filters.

    Notes
    -----
    **JIT-compatible**: no, operates on a list of dataclass entries.

    Examples
    --------
    >>> entry = ZeropointEntry(
    ...     survey="TEST",
    ...     release="v1",
    ...     filter_name="F150W",
    ...     mag_offset=0.1,
    ...     fractional_sys_err=0.05,
    ...     source="test",
    ... )
    >>> flux_c, err_c = apply_zeropoints(np.array([100.0]), np.array([5.0]), [entry])
    """
    flux_arr = np.asarray(flux, dtype=float)
    err_arr = np.asarray(flux_err, dtype=float)

    if flux_arr.shape[-1] != len(entries):
        raise ValueError(
            f"Number of entries ({len(entries)}) does not match "
            f"number of filters ({flux_arr.shape[-1]})"
        )

    # Copy arrays to avoid in-place mutation
    flux_corrected = flux_arr.copy()
    err_corrected = err_arr.copy()

    # Apply each entry
    for i, entry in enumerate(entries):
        # Magnitude offset: flux_new = flux_old * 10^(-0.4 * mag_offset)
        mag_factor = 10.0 ** (-0.4 * entry.mag_offset)
        flux_corrected[..., i] = flux_arr[..., i] * mag_factor
        err_corrected[..., i] = err_arr[..., i] * mag_factor

        # Add systematic floor in quadrature
        if entry.fractional_sys_err > 0:
            sys_floor = entry.fractional_sys_err * flux_corrected[..., i]
            err_corrected[..., i] = np.sqrt(err_corrected[..., i] ** 2 + sys_floor**2)

    return flux_corrected, err_corrected
