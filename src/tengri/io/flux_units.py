# SPDX-License-Identifier: BSD-3-Clause
"""Decimal flux-unit scale shared by the spectrum readers.

Survey files declare flux as ``10**-17 erg/(s cm2 Angstrom)`` (DESI ``BUNIT``,
SDSS ``TUNIT``). Every reader multiplies the stored values by the scale that
string declares so the result is in erg/s/cm^2/A, the unit
:class:`~tengri.io.arrays.SpectrumTuple` documents.
"""

from __future__ import annotations

import re

# ``10**-17 erg/(s cm2 Angstrom)`` / ``1e-17 ...`` -> the decimal exponent.
_SCALE_RE = re.compile(r"^\s*(?:10\*\*|1e|10\^)\s*([+-]?\d+)", re.IGNORECASE)


def bunit_scale(unit: str | None) -> float:
    """Decimal scale factor a flux unit string declares.

    Parameters
    ----------
    unit : str or None
        The ``BUNIT`` header or ``TUNIT`` column value, or ``None`` when absent.

    Returns
    -------
    float
        The multiplicative scale, or ``1.0`` when no leading power of ten is
        declared (an unlabelled file is passed through unchanged rather than
        guessed at).
    """
    if not unit:
        return 1.0
    match = _SCALE_RE.match(str(unit))
    return 10.0 ** int(match.group(1)) if match else 1.0
