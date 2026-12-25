# SPDX-License-Identifier: BSD-3-Clause
"""On-disk budget (LRU trim) for the precompute cache.

``~/.cache/tengri_precomp`` persists the photometry z-table, the IGM sub-band
and exact-fold tables, the IGM rest-frame node tables and the per-age Cue tables: content-hashed
``*.npz`` files written once and read on every build. Nothing evicted them --
the cache sat at 24 GB on one machine while the JAX compile cache beside it
held its 8 GiB cap (#3485). This module mirrors
:mod:`tengri.utils.jax_cache` exactly:

- the budget is :data:`DEFAULT_MAX_CACHE_BYTES` (the JAX default), overridable
  with ``TENGRI_PRECOMP_CACHE_MAX_GB``; ``0`` is unbounded;
- the trim runs at import (via ``enable_precomp_cache``), is non-blocking, and
  deletes least-recently-used entries down to 80 % of the budget;
- the trim is skipped when another process holds the trim lock;
- ``tengri.clear_cache()`` clears this directory too and counts its bytes.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import warnings
from collections.abc import Callable
from pathlib import Path

from tengri.utils import jax_cache
from tengri.utils.atomic_io import atomic_path

logger = logging.getLogger(__name__)

_ENV_DISABLE = "TENGRI_DISABLE_PRECOMP_CACHE"
_ENV_DIR = "TENGRI_PRECOMP_CACHE_DIR"
_ENV_MAX_GB = "TENGRI_PRECOMP_CACHE_MAX_GB"

#: Default ceiling for the precompute cache [bytes]. The issue asks for "a few
#: GiB", and the JAX compile cache's default is the number already chosen for
#: the same job in the same directory family (#1507, #3485), so the two caps
#: agree. Override with ``TENGRI_PRECOMP_CACHE_MAX_GB``; set it to ``0`` for
#: the old unbounded behavior.
DEFAULT_MAX_CACHE_BYTES = jax_cache.DEFAULT_MAX_CACHE_BYTES

UNBOUNDED_CACHE = jax_cache.UNBOUNDED_CACHE


def default_cache_dir() -> Path:
    """Resolve the precompute cache directory, ignoring the disable flag."""
    custom = os.environ.get(_ENV_DIR, "").strip()
    return Path(custom) if custom else Path.home() / ".cache" / "tengri_precomp"


def cache_dir() -> Path | None:
    """Resolve the precompute cache directory, or ``None`` when disabled.

    ``TENGRI_DISABLE_PRECOMP_CACHE=1`` opts out; ``TENGRI_PRECOMP_CACHE_DIR``
    overrides the location.
    """
    if os.environ.get(_ENV_DISABLE):
        return None
    return default_cache_dir()


def _resolve_max_size(explicit: int | None) -> int:
    """Cache ceiling in bytes: explicit argument, else env, else the default.

    ``TENGRI_PRECOMP_CACHE_MAX_GB=0`` maps to :data:`UNBOUNDED_CACHE`, restoring
    the pre-#3485 behavior for anyone who wants it.
    """
    return jax_cache._resolve_max_size(explicit, _ENV_MAX_GB, DEFAULT_MAX_CACHE_BYTES)


def _precomp_entries(target: Path) -> list:
    """Entries of the precompute cache: a single ``*.npz`` per entry.

    Each entry is ``(used_ns, paths, size)`` for one top-level ``*.npz`` file.
    Entries used inside the grace window are dropped; entries racing a delete
    contribute no stats.
    """
    grace_ns = time.time_ns() - jax_cache._TRIM_GRACE_SECS * 10**9
    entries = []
    for entry in os.scandir(target):
        if entry.is_file() and entry.name.endswith(".npz"):
            path = target / entry.name
            try:
                st = path.stat()
            except OSError:
                continue  # raced with a delete
            used = max(st.st_mtime_ns, st.st_atime_ns)
            if used > grace_ns:
                continue  # being written or just read: leave it
            entries.append((used, [path], st.st_size))
    return entries


def trim_precomp_cache(
    cache_dir: str | os.PathLike[str], max_bytes: int, *, target_fraction: float = 0.8
) -> int:
    """Delete least-recently-used entries until the cache is under its budget.

    Does nothing while the directory is within ``max_bytes``. Otherwise removes
    whole ``*.npz`` entries, oldest first, until the directory is at most
    ``target_fraction * max_bytes``. Entries used in the last minute are kept.
    Only ``*.npz`` files directly in ``cache_dir`` are touched (symlinks are
    unlinked, never followed; subdirectories and any other files are left
    alone). The trim lock is tried without waiting: if another process holds
    it (or ``filelock`` is missing), this call returns 0 and leaves the cache
    alone, so ``import tengri`` never blocks behind another process (#3623).

    Returns
    -------
    int
        Bytes freed; ``0`` if nothing was trimmed.
    """
    target = Path(cache_dir)
    if not jax_cache._eviction_supported() or jax_cache.cache_size_bytes(target) <= max_bytes:
        return 0
    return jax_cache._trim_entries(
        target,
        max_bytes,
        lambda: _precomp_entries(target),
        target_fraction,
        "precompute cache",
    )


def enable_precomp_cache(
    cache_dir: str | os.PathLike[str] | None = None, *, max_size_bytes: int | None = None
) -> Path | None:
    """Trim the on-disk precompute cache to its budget.

    Mirrors :func:`tengri.utils.jax_cache.enable_persistent_cache`: called once
    per ``import tengri``, non-blocking, never raises. ``cache_dir`` defaults
    to the resolved ``TENGRI_PRECOMP_CACHE_DIR`` (or
    ``~/.cache/tengri_precomp``); pass it explicitly to relocate the trim.

    Parameters
    ----------
    cache_dir : str or PathLike or None
        Directory to trim. If ``None``, resolves via :func:`cache_dir`.
    max_size_bytes : int or None
        Size budget [bytes]; if the directory exceeds it,
        :func:`trim_precomp_cache` deletes least-recently-used entries.
        Defaults to ``TENGRI_PRECOMP_CACHE_MAX_GB`` (8 GiB); ``0`` disables the
        cap.

    Returns
    -------
    Path or None
        The trimmed directory, or ``None`` when the cache is disabled
        (``TENGRI_DISABLE_PRECOMP_CACHE`` is set) or the directory is absent.
    """
    if os.environ.get(_ENV_DISABLE):
        logger.debug("TENGRI_DISABLE_PRECOMP_CACHE set; precompute cache trim skipped")
        return None  # caching off: no trim either

    target = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()

    cap = _resolve_max_size(max_size_bytes)
    if cap != UNBOUNDED_CACHE and target.exists():
        trim_precomp_cache(target, cap)
    return target


def clear_precomp_cache(cache_dir: str | os.PathLike[str] | None = None) -> int:
    """Remove all entries from the precompute cache directory.

    The directory itself is preserved (the cache stays enabled). Use after a
    ``pip install -U`` that re-bakes the tables, or periodically for general
    housekeeping.

    Parameters
    ----------
    cache_dir : str or PathLike or None
        Directory to clear. Defaults to :func:`default_cache_dir`.

    Returns
    -------
    int
        Bytes reclaimed.
    """
    target = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    if not target.exists():
        return 0
    freed = jax_cache.cache_size_bytes(target)
    for child in target.iterdir():
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                continue
    freed_mb = freed / 1024**2
    logger.info("Cleared tengri precompute cache at %s (%.1f MB reclaimed)", target, freed_mb)
    return freed


#: Cache directories whose failed write has been reported in this process (#3609, #4088).
_WARNED_DIRS: set[str] = set()


def write_cache_file(
    cache_dir: str | os.PathLike[str], filename: str, write: Callable[[str], None]
) -> None:
    """Write one cache file atomically; a failed write warns once and never raises.

    The cache is optional, so an ``OSError`` (full disk, read-only or uncreatable
    directory) costs a recompute, not the build. The warning is given once per directory
    and process.

    Parameters
    ----------
    cache_dir : str or os.PathLike
        Cache directory, created when missing.
    filename : str
        Name of the file inside ``cache_dir``.
    write : callable
        Receives the temporary path to write. It keeps the suffix of ``filename``.
    """
    directory = Path(cache_dir)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with atomic_path(directory / filename) as tmp:
            write(tmp)
    except OSError as exc:
        if str(directory) not in _WARNED_DIRS:
            _WARNED_DIRS.add(str(directory))
            warnings.warn(
                f"Precompute cache directory {directory} is not writable ({exc}); "
                "tables are recomputed instead of cached.",
                stacklevel=3,
            )
