# SPDX-License-Identifier: BSD-3-Clause
"""Content-hashed cache for the sub-band IGM transmission table.

``IGMSEDComponent.subband_node_transmission`` evaluates the IGM transmission at
every sub-band quadrature node on the photometry z-grid; a Python loop over
the z axis, one :func:`igm_absorption` call per redshift. It is a **build-time
constant**, so neither the JAX compilation cache nor the photometry z-table
cache covers it, and every ``SEDModel.build`` re-paid it in full: measured at
~9 s per build on a free-redshift model against ~0.3 s with ``igm='none'``,
identical across three consecutive builds in one process (#1453).

The z-table computed in the same call is content-hashed to
``~/.cache/tengri_precomp``; this is the piece that was left over.

Key completeness
----------------
A cross-process cache whose key omits an input returns wrong physics silently
and persistently; that is exactly how #1122 happened, and the z-table's own
key carries a comment about it. So the key here is every field of a frozen
request dataclass (``SubbandRequest``, ``SubbandBandRequest``): a new input is
a new field, and the perturbation test derives its population from
``dataclasses.fields``, so a field that does not move the digest is caught.

``subband_node_transmission`` reads exactly three things on its cacheable path:

* ``subband_waves_rest``: the node wavelengths, by content;
* ``z_grid``: the redshift grid, by content;
* ``config.igm_model``: which transmission law.

The other two config fields cannot reach it: ``igm_patchy`` and ``use_dla``
both read *free parameters* at apply time, so the method returns ``None`` for
them before any of this runs and the exact path is kept. They are folded into
the key regardless, so that if that gate is ever loosened a stale entry cannot
outlive the change.

:data:`_CACHE_VERSION` invalidates every entry when the transmission formula or
the table layout changes; bump it in the same commit as any such change.
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from tengri._cache_keys import array_key, frozen_dataclass_key, stable_digest
from tengri.utils.atomic_io import atomic_path

__all__ = [
    "EXACT_FOLD_PREFIX",
    "cache_dir",
    "cache_key",
    "clear_memo",
    "exact_fold_key",
    "load",
    "memo_get",
    "memo_put",
    "store",
]

#: Bump when the stored table's meaning changes (transmission formula, node
#: layout, dtype convention). Entries keyed with an older version are ignored.
#: 3 -> 4: the sub-band node table is evaluated in one jitted program over z
#: (#2769); values move by up to ~4e-14 relative from the eager per-z loop.
_CACHE_VERSION = 5

#: Version of the exact-fold ratio table (:class:`ExactFoldRequest`), separate
#: from :data:`_CACHE_VERSION` because the two tables change for different
#: reasons. Bump when :mod:`tengri.components.igm.exact_fold` changes what it stores.
_EXACT_FOLD_CACHE_VERSION = 6
#: 1 -> 2: the entry stores (ratio, with-IGM nodes) stacked, not the ratio alone.
#: 2 -> 3: the cached with-IGM stellar nodes are weighted by the exact young/old split.
#: 3 -> 4: sub-band integrals are read off node weights, not as differences of one
#: running total (#2769); faint-chunk ratios and nodes move by up to 2.5e-7 relative.
#: 4 -> 5: the entry stores (ratio, nodes, folded integral, folded numerator) stacked (#3541).
#: 5 -> 6: the entry stores (folded integral, folded numerator) only; the ratio and
#: with-IGM nodes are not read from the table.

#: File prefix of the exact-fold ratio tables; the node tables use the default.
EXACT_FOLD_PREFIX = "igm_exact_fold"

#: In-process memo. The on-disk layer alone still costs an npz read per build,
#: and #1453 measured repeat builds *within* one process re-paying in full.
_MEMO: OrderedDict[str, np.ndarray] = OrderedDict()

#: Tables kept in the memo. The largest is ~0.7 GB and the disk copy serves repeats,
#: so an unbounded memo holds every model built in the process (#3612).
_MEMO_MAX_ENTRIES = 2

#: Whether the unwritable-cache warning has been emitted in this process (#3609).
_STORE_WARNED = False


@dataclasses.dataclass(frozen=True)
class SubbandRequest:
    """Request dataclass for sub-band IGM transmission table, keyed by every field.

    All fields are hashable (tuples, arrays via array_key, scalars, strings).
    Each field represents a dimension of the transmission table computation.
    """

    #: Schema version: bump when the table structure changes
    version: int
    #: Array key for rest-frame sub-band node wavelengths
    waves_rest: tuple
    #: Array key for redshift grid
    z_grid: tuple
    #: IGM transmission law name ("inoue", "madau", etc.)
    igm_model: str
    #: Whether patchy reionization is modeled (currently unused on this path)
    igm_patchy: bool
    #: Whether DLAs are included (currently unused on this path)
    use_dla: bool
    #: Whether JAX X64 mode is enabled
    x64: bool
    #: JAX backend name
    backend: str


@dataclasses.dataclass(frozen=True)
class SubbandBandRequest(SubbandRequest):
    """Extended request for band-factor (filter-averaged) transmission table.

    Inherits all SubbandRequest fields and adds filter and convolution convention.

    The band path carries ``igm_patchy`` and ``use_dla`` at their constant
    ``False``: the precomputable path is disabled when either is set
    (``IGMSEDComponent.precompute``), so they are kept at their constants rather
    than dropped from the key.
    """

    #: ``BandSpec.key()``: filter curves, convention, sub-band scheme and Lyman gate
    bands: str


@dataclasses.dataclass(frozen=True)
class ExactFoldRequest:
    """Every input of the exact-fold ratio table (``exact_fold.subband_fold_table``).

    The ``bands`` digest (``BandSpec.key()``) fixes the sub-band partition the ratio is
    taken over; a table built under one partition multiplies a tensor built under another
    with no shape error, so every field of the spec is part of it.
    """

    #: Schema version (:data:`_EXACT_FOLD_CACHE_VERSION`)
    version: int
    #: Array key for the rest-frame SSP wavelength grid
    ssp_wave: tuple
    #: Array key for the SSP template cube
    ssp_flux: tuple
    #: ``BandSpec.key()``: filter curves, convention, sub-band scheme and Lyman gate
    bands: str
    #: Array key for the redshift grid
    z_grid: tuple
    #: IGM transmission law name
    igm_model: str
    #: Whether JAX X64 mode is enabled
    x64: bool
    #: JAX backend name
    backend: str


def cache_dir() -> Path | None:
    """Resolve the on-disk cache directory, or ``None`` when disabled.

    Shares ``TENGRI_DISABLE_PRECOMP_CACHE`` / ``TENGRI_PRECOMP_CACHE_DIR`` with
    the photometry z-table, so one pair of knobs governs both halves of the
    build-time precompute.
    """
    from tengri.utils.precomp_cache import cache_dir as _shared_cache_dir

    return _shared_cache_dir()


def cache_key(waves_rest, z_grid, igm_model, *, igm_patchy=False, use_dla=False) -> str:
    """Content hash over everything the transmission table depends on.

    Includes session precision (jax_enable_x64) and JAX backend since the
    transmission values are computed through JAX and inherit session precision.
    Contamination without these: float32 session writes an entry, float64
    session reads it (~1e-7 relative error silently poisoning precision
    benchmarks/parity tests that share a cache dir between arms). Issue #2024.

    The key is built from a frozen SubbandRequest dataclass, ensuring every
    input dimension is represented: omitting a field cannot be a silent bug
    because the dataclass has every field explicitly listed and type-annotated.

    Parameters
    ----------
    waves_rest : array_like
        Sub-band node wavelengths [Angstrom], rest frame. Hashed by content
        *and* shape: two tables with the same values in a different layout
        index different nodes.
    z_grid : array_like
        Redshift grid the table is evaluated on.
    igm_model : str
        Transmission law name (``"inoue"``, ``"madau"``, ...).
    igm_patchy, use_dla : bool, optional
        Included for the reason given in the module docstring: the current
        gate makes them unreachable, and the key should not depend on that
        staying true.

    Returns
    -------
    str
        Hex digest.
    """
    import jax

    req = SubbandRequest(
        version=_CACHE_VERSION,
        waves_rest=array_key(waves_rest),
        z_grid=array_key(z_grid),
        igm_model=str(igm_model),
        igm_patchy=bool(igm_patchy),
        use_dla=bool(use_dla),
        x64=bool(jax.config.jax_enable_x64),
        backend=jax.default_backend(),
    )

    return stable_digest(repr(frozen_dataclass_key(req)).encode())


def band_factor_key(wave_rest, bands, z_grid, igm_model) -> str:
    """Content hash for the filter-averaged band-factor table.

    A second key rather than a parameter on :func:`cache_key`, because the two
    tables consume different things and sharing one key function would invite
    hashing a field that only one of them reads.

    ``precompute_band_factors`` integrates the transmission against each filter
    response, so its result depends on the filter curves and the convolution
    convention as well: inputs the sub-band node table never sees.

    Includes session precision (jax_enable_x64) and JAX backend since the
    band factor values are computed through JAX and inherit session precision.
    Contamination without these: float32 session writes an entry, float64
    session reads it (~1e-7 relative error silently poisoning precision
    benchmarks/parity tests that share a cache dir between arms). Issue #2024.

    The key is built from a frozen SubbandBandRequest dataclass, ensuring every
    input dimension is represented: omitting a field cannot be a silent bug.

    Parameters
    ----------
    wave_rest : array_like
        Rest-frame wavelength grid [Angstrom].
    bands : BandSpec
        Filter curves (hashed in order: the table is indexed by filter position, so a
        reordering is a different table), convention, sub-band scheme and Lyman gate.
    z_grid : array_like
        Redshift nodes.
    igm_model : str
        Transmission law name.

    Returns
    -------
    str
        Hex digest.
    """
    import jax

    req = SubbandBandRequest(
        version=_CACHE_VERSION,
        waves_rest=array_key(wave_rest),
        z_grid=array_key(z_grid),
        igm_model=str(igm_model),
        igm_patchy=False,
        use_dla=False,
        bands=bands.key(),
        x64=bool(jax.config.jax_enable_x64),
        backend=jax.default_backend(),
    )

    return stable_digest(repr(frozen_dataclass_key(req)).encode())


def exact_fold_key(ssp_data, bands, z_grid, *, igm_model) -> str:
    """Content hash for the exact-fold ratio table.

    Includes session precision and backend for the reason given on
    :func:`cache_key` (#2024): the transmission is evaluated through JAX.

    Parameters
    ----------
    ssp_data : SSPData
        Template grid; hashed by wavelength grid and flux cube.
    bands : BandSpec
        Filter curves (hashed in order), convention and the sub-band partition.
    z_grid : array_like
        Redshift nodes.
    igm_model : str
        Transmission law name.

    Returns
    -------
    str
        Hex digest.
    """
    import jax

    req = ExactFoldRequest(
        version=_EXACT_FOLD_CACHE_VERSION,
        ssp_wave=array_key(ssp_data.ssp_wave),
        ssp_flux=array_key(ssp_data.ssp_flux),
        bands=bands.key(),
        z_grid=array_key(z_grid),
        igm_model=str(igm_model),
        x64=bool(jax.config.jax_enable_x64),
        backend=jax.default_backend(),
    )
    return stable_digest(repr(frozen_dataclass_key(req)).encode())


def _enabled() -> bool:
    """Whether caching is on at all.

    Both layers honor ``TENGRI_DISABLE_PRECOMP_CACHE``, not just the disk one.
    A kill-switch that leaves an in-process memo serving is a partial switch
    that reads as total: ``tests/conftest.py`` disables the precomp cache for
    hermeticity, and a live memo would quietly share a table between two tests
    that each believe they built from scratch. Read per call rather than at
    import, so a test that sets the variable with ``monkeypatch`` takes effect.
    """
    return not os.environ.get("TENGRI_DISABLE_PRECOMP_CACHE")


def memo_get(key: str):
    """In-process lookup, or ``None`` (always ``None`` when caching is off)."""
    if not _enabled():
        return None
    table = _MEMO.get(key)
    if table is not None:
        _MEMO.move_to_end(key)
    return table


def memo_put(key: str, table) -> None:
    """Record in the in-process memo, unless caching is off."""
    if not _enabled():
        return
    _MEMO[key] = np.asarray(table)
    _MEMO.move_to_end(key)
    while len(_MEMO) > _MEMO_MAX_ENTRIES:
        _MEMO.popitem(last=False)


def clear_memo() -> None:
    """Drop the in-process memo. Used by tests; harmless at runtime."""
    _MEMO.clear()


def _shape_matches(shape: tuple, expected: tuple) -> bool:
    """Whether ``shape`` matches ``expected``, where ``None`` in ``expected`` is a wildcard."""
    return len(shape) == len(expected) and all(
        e is None or int(e) == int(s) for s, e in zip(shape, expected, strict=True)
    )


def load(key: str, *, prefix: str = "igm_subband", expected_shape: tuple | None = None):
    """Load a cached table from disk; ``None`` means the entry is absent.

    ``None`` is returned only on a miss: the cache is disabled, or no entry
    exists under ``key``. An entry that exists but cannot be read raises
    :class:`RuntimeError` rather than being recomputed silently (#3285): the
    file is then either corrupt or not written by this code, and either way
    the user should know which file to delete.

    Parameters
    ----------
    key : str
        Content hash from one of the key functions in this module.
    prefix : str, optional
        File prefix selecting the table family.
    expected_shape : tuple, optional
        Shape the table must have, derived by the caller from the redshift
        grid and node layout. ``None`` entries are wildcards. A mismatch
        raises :class:`ValueError`.

    Returns
    -------
    ndarray or None
        The stored table, or ``None`` on a miss.

    Raises
    ------
    RuntimeError
        If the entry exists but cannot be read as a table.
    ValueError
        If the stored table's shape differs from ``expected_shape``.
    """
    directory = cache_dir()
    if directory is None:
        return None
    path = directory / f"{prefix}_{key}.npz"
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            table = np.asarray(data["table"])
    except Exception as exc:
        raise RuntimeError(
            f"IGM cache entry {path} exists but cannot be read ({exc!r}). "
            "It is corrupt or was not written by tengri; delete it to recompute."
        ) from exc
    if expected_shape is not None and not _shape_matches(table.shape, expected_shape):
        raise ValueError(
            f"IGM cache entry {path} holds a table of shape {table.shape}, but the "
            f"redshift grid and node layout require {expected_shape} (None = any). "
            "Delete the entry to recompute."
        )
    return table


def store(key: str, table, *, prefix: str = "igm_subband") -> None:
    """Persist a table, warning once and declining if the cache is unwritable.

    Writes via :func:`~tengri.utils.atomic_io.atomic_path`, so a process
    interrupted mid-write cannot leave a truncated entry that a later run would
    read as valid, and a failed write leaves no temporary file behind.
    """
    global _STORE_WARNED
    directory = cache_dir()
    if directory is None:
        return
    path = directory / f"{prefix}_{key}.npz"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # atomic_path keeps the ``.npz`` suffix, which savez_compressed needs.
        with atomic_path(path) as tmp:
            np.savez_compressed(tmp, table=np.asarray(table))
    except OSError as exc:
        if not _STORE_WARNED:
            _STORE_WARNED = True
            warnings.warn(
                f"IGM cache directory {directory} is not writable ({exc}); "
                "tables are recomputed instead of cached.",
                stacklevel=2,
            )
