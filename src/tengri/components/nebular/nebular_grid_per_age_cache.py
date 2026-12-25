# SPDX-License-Identifier: BSD-3-Clause
"""Disk cache of the per-age Cue nebular table (#4598).

Tabulating the default three-axis grid (5632 nodes) takes minutes, so the tabulated factors
are kept beside the other precompute tables (:mod:`tengri.utils.precomp_cache`).

The key is taken from what the build runs, not from a list of the user's settings. It hashes
the lowered program of one chunk of nodes together with its constants (SSP spectra, Cue
weights, resolved parameters, the tabulated history), so everything the traced half of the
build reads is in it. The other half runs in NumPy on the fields of the setup, which are
hashed by value. A new input of either half reaches the key without an edit here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import json
import logging
import os
import zipfile

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from tengri._cache_keys import array_key, baked, stable_digest
from tengri.components.nebular import nebular_grid_dust_build, nebular_grid_per_age_read
from tengri.utils import (
    band_projection,
    blas_threads,
    filter_convention,
    gaussian_segments,
    grid_interp,
    physics_constants,
    scale,
)
from tengri.utils.precomp_cache import cache_dir, write_cache_file

logger = logging.getLogger(__name__)

#: Version of the table code. Bump it when a stored value changes through NumPy code outside
#: the modules whose source :func:`_host_code_digest` hashes, or when the file layout changes.
TABLE_VERSION = 1

#: Setup fields left out of the key: the first three act on the stored values only through the
#: traced program, whose hash covers them; ``line_weights`` is a memo filled during the build.
_SETUP_NOT_KEYED = ("model", "twin", "dust_component", "line_weights")


@dataclasses.dataclass(frozen=True)
class PerAgeFactors:
    """The tabulated part of a per-age table: everything the loop over nodes produces.

    Attributes
    ----------
    log_lines : ndarray, shape (n_node, n_age, n_line)
        Log10 per-photon line luminosities [dex re erg/s per (photon/s)].
    u : ndarray, shape (n_node, n_age, rank)
        Age factors of the channel matrix.
    v : ndarray, shape (n_node, rank, n_ch)
        Channel factors of the channel matrix.
    line_waves, line_sigma_kms : ndarray, shape (n_sed_line,)
        Rest wavelengths [Angstrom] and widths [km/s] of the rendered lines; empty when the
        nebular component publishes none.
    worst_error : float
        Largest departure found by the bound check.
    worst_where : str
        Node and channel of ``worst_error``.
    """

    log_lines: np.ndarray
    u: np.ndarray
    v: np.ndarray
    line_waves: np.ndarray
    line_sigma_kms: np.ndarray
    worst_error: float
    worst_where: str


_ARRAYS = ("log_lines", "u", "v", "line_waves", "line_sigma_kms")


def _program_digest(lowered) -> str | None:
    """Digest of a lowered program and its constants, or None when they cannot be read.

    JAX passes large constants beside the program text. Where this JAX does not expose them
    the text alone would give two different models one key, so there is no key.
    """
    constants = getattr(getattr(lowered, "_lowering", None), "const_args", None)
    text = lowered.as_text(debug_info=False)
    if constants is None or "__elided__" in text:
        return None
    digest = hashlib.blake2b(text.encode(), digest_size=16)
    for value in constants:
        digest.update(repr(array_key(value)).encode())
    return digest.hexdigest()


def _host_modules() -> tuple:
    """Modules whose code or constants the NumPy half of the build uses."""
    from tengri.components.nebular import nebular_grid_per_age

    return (
        nebular_grid_per_age,
        nebular_grid_per_age_read,
        nebular_grid_dust_build,
        band_projection,
        blas_threads,
        filter_convention,
        gaussian_segments,
        grid_interp,
        physics_constants,
        scale,
    )


def _host_code_digest() -> str:
    """Digest of the source of :func:`_host_modules`."""
    return stable_digest("".join(inspect.getsource(m) for m in _host_modules()).encode())


def factors_key(core, setup, pts, chunk: int, **build) -> str | None:
    """Key of the tabulated factors, or None when they are not to be cached.

    Parameters
    ----------
    core : callable
        The jitted, vmapped node evaluation.
    setup : PerAgeSetup
        Inputs of the build.
    pts : ndarray, shape (n_node, n_axis)
        Grid nodes.
    chunk : int
        Nodes evaluated per call of ``core``.
    **build
        Further settings of the NumPy half (rank floor and cap, bound, column layout).

    Returns
    -------
    str or None
        None with the cache switched off, or when the program's constants cannot be read.

    Notes
    -----
    **JIT-compatible**: no; build time only. Traces ``core`` but does not compile it.
    """
    if cache_dir() is None:
        return None
    program = _program_digest(core.lower(pts[:chunk]))
    if program is None:
        return None
    fields = {
        f.name: getattr(setup, f.name)
        for f in dataclasses.fields(setup)
        if f.name not in _SETUP_NOT_KEYED
    }
    request = {
        "version": TABLE_VERSION,
        "host_code": _host_code_digest(),
        "program": program,
        "setup": fields,
        "nodes": pts,
        "chunk": chunk,
        "build": build,
        # Other versions may round differently; a reload must be bit-identical to a build.
        "libraries": (np.__version__, jax.__version__, jaxlib.__version__),
        "float": str(jnp.result_type(float)),
        "backend": jax.default_backend(),
    }
    return stable_digest(repr(baked(request)).encode())


def _filename(key: str) -> str:
    return f"nebular_per_age_{key}.npz"


def load_factors(key: str | None, *, n_node: int, n_age: int, n_line: int, n_ch: int):
    """The stored factors of ``key``, or None when absent, unreadable or of another shape."""
    directory = cache_dir()
    if key is None or directory is None:
        return None
    path = directory / _filename(key)
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in _ARRAYS}
            meta = json.loads(str(data["meta"]))
        factors = PerAgeFactors(**arrays, **meta)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        logger.warning("The saved nebular table %s cannot be read (%s); rebuilding.", path, exc)
        return None
    rank = factors.u.shape[-1]
    expected = ((n_node, n_age, n_line), (n_node, n_age, rank), (n_node, rank, n_ch))
    line_shape = factors.line_waves.shape
    if (factors.log_lines.shape, factors.u.shape, factors.v.shape) != expected or (
        len(line_shape) != 1 or factors.line_sigma_kms.shape != line_shape
    ):
        logger.warning("The saved nebular table %s has another shape; rebuilding.", path)
        return None
    # The trim deletes the least recently used files, and access times are not kept everywhere.
    with contextlib.suppress(OSError):
        os.utime(path)
    return factors


def store_factors(key: str | None, factors: PerAgeFactors) -> None:
    """Save the factors atomically; a failed write warns once and never raises."""
    directory = cache_dir()
    if key is None or directory is None:
        return
    arrays = {name: getattr(factors, name) for name in _ARRAYS}
    meta = json.dumps({"worst_error": factors.worst_error, "worst_where": factors.worst_where})
    write_cache_file(directory, _filename(key), lambda tmp: np.savez(tmp, meta=meta, **arrays))


def announce_build(key: str | None, n_node: int) -> None:
    """Say once per build what is being computed, since a large grid takes minutes."""
    kept = (
        "it is not saved, so the next process builds it again"
        if key is None
        else f"it is saved in {cache_dir()} for later runs"
    )
    # Warning level: the package configures no handler, so an INFO line would not be seen.
    logger.warning(
        "Building the Cue nebular table (%d grid nodes); a large grid takes minutes, and %s.",
        n_node,
        kept,
    )
