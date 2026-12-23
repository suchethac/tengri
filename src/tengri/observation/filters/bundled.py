# SPDX-License-Identifier: BSD-3-Clause
"""Measured filter curves shipped inside the package.

Most tengri bandpasses are fetched from the SVO Filter Profile Service and
cached, and bands that are really a receiver window or a detector energy range
are served as top-hats from :mod:`tengri.observation.filters.synthetic`. This
module covers the third case: a real, measured curve that SVO does not serve in
the form the data were taken in, so the numbers have to travel with the package.

7DT is the worked example. The 23 curves are total system response, detector QE
and optics included, which is what the program's ADU were measured through. A
filter-glass-only curve fetched from elsewhere would be a different quantity.
See ``tengri/data/filters_7dt/PROVENANCE.md``.

Resolution order in :func:`tengri.observation.filters.load_filter` puts these
*after* both user routes and *before* the SVO registry, so a user can still
shadow a bundled curve with their own, exactly as they can shadow an SVO one.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import jax.numpy as jnp

from tengri.config.exceptions import TengriIOError
from tengri.observation.photometry import FilterCurve
from tengri.registry import _RegistryTable

__all__ = ["BUNDLED_FILTER_REGISTRY", "list_bundled_filters", "load_bundled_filter"]

# Package holding the .dat files, and the bands it provides.
_SEVENDT_PACKAGE = "tengri.data.filters_7dt"

_SEVENDT_BANDS: tuple[str, ...] = (
    "g",
    "r",
    "i",
    *(f"m{lam}" for lam in range(400, 900, 25)),
)

# Registry: filter name -> (package, resource file name).
BUNDLED_FILTER_REGISTRY: dict[str, tuple[str, str]] = {
    f"7dt_{band}": (_SEVENDT_PACKAGE, f"7dt_{band}.dat") for band in _SEVENDT_BANDS
}


def _resource_path(name: str) -> Path:
    """Filesystem path of a bundled curve, via ``importlib.resources``.

    Parameters
    ----------
    name : str
        Registered filter name, e.g. ``"7dt_m400"``.

    Returns
    -------
    pathlib.Path
        Path to the two-column ``.dat`` file.

    Raises
    ------
    KeyError
        If *name* is not a bundled curve.
    """
    package, filename = BUNDLED_FILTER_REGISTRY[name]
    return Path(str(resources.files(package).joinpath(filename)))


def load_bundled_filter(name: str) -> FilterCurve:
    """Load a filter curve that ships inside the package.

    Parameters
    ----------
    name : str
        Registered bundled name, e.g. ``"7dt_m400"``.

    Returns
    -------
    FilterCurve
        Immutable curve with wavelength in Angstrom.

    Raises
    ------
    KeyError
        If *name* is not in :data:`BUNDLED_FILTER_REGISTRY`.
    :class:`~tengri.config.exceptions.TengriIOError`
        If the curve file is not present -- for example in an installed wheel,
        because the 7DT curves are not shipped there (see below).

    Notes
    -----
    The 23 bundled 7DT curves are excluded from the release build
    ([tool.setuptools.package-data] in pyproject.toml, #2140): redistribution
    permission for the delivered curves is not on record, so they travel in
    the repository and in a git checkout, not in the PyPI wheel. A missing
    curve raises a loud error naming where to get it instead of failing deep
    in the loader or falling back to a different curve.

    No unit heuristic runs here. Bundled curves are converted to Angstrom once,
    at build time by ``tools/build_7dt_filter_curves.py``, and their conversion
    is pinned by a test rather than re-guessed on every load.

    Examples
    --------
    >>> from tengri.observation.filters.bundled import load_bundled_filter
    >>> fc = load_bundled_filter("7dt_m400")
    >>> bool(fc.wave.min() > 3000.0)
    True
    """
    from tengri.observation.filters.custom import _load_filter_file

    try:
        path = _resource_path(name)
    except ModuleNotFoundError:
        # The package itself is absent from this install (excluded from the
        # wheel, #2140): every bundled curve is unavailable, not just one file.
        raise _not_shipped(name, "this install does not include the 7DT package") from None

    if not path.is_file():
        raise _not_shipped(name, f"{path} does not exist")

    wave, trans = _load_filter_file(path)
    return FilterCurve(wave=jnp.array(wave), trans=jnp.array(trans), name=name)


def _not_shipped(name: str, detail: str) -> TengriIOError:
    """Clear error for a 7DT curve that this install does not carry."""
    return TengriIOError(
        f"7DT filter curve '{name}' cannot be loaded: {detail}\n"
        "The bundled 7DT filter curves are not shipped in the PyPI wheel: "
        "src/tengri/data/filters_7dt is excluded from the release build "
        "(#2140).\n"
        "To use the 7dt_* bands, install from a git checkout of the "
        "repository (src/tengri/data/filters_7dt/*.dat), or obtain the "
        "delivered curves from Eunjae Herr, Im Lab, Seoul National "
        "University (7DT_transmission_23bands, delivered 2026-08-27) and "
        "place the .dat files on $TENGRI_FILTER_DIR or in "
        "src/tengri/data/filters_7dt/."
    )


def list_bundled_filters() -> _RegistryTable:
    """List the measured curves that ship inside the package.

    Returns
    -------
    _RegistryTable
        One row per curve, with columns ``name`` (the alias
        :func:`tengri.load_filter` accepts), ``kind``, ``facility`` and
        ``band``. Prints as a table, also renders as HTML in Jupyter; use
        ``.names()`` for the bare names.

    Notes
    -----
    These are measured total system response, not approximations, so unlike
    :func:`list_synthetic_bands` they also appear in
    :func:`tengri.list_filters` alongside the SVO curves. This menu answers the
    narrower question of which curves travel with the package rather than being
    fetched and cached.

    Not JAX-compatible; a discovery helper, not a forward-model function.

    Examples
    --------
    >>> list_bundled_filters().names()[:2]
    ['7dt_g', '7dt_i']
    """
    rows = []
    for name in sorted(BUNDLED_FILTER_REGISTRY):
        facility, _, band = name.partition("_")
        rows.append(
            {
                "name": name,
                "kind": "bundled_filter",
                "facility": facility.upper(),
                "band": band,
            }
        )
    return _RegistryTable(rows)
