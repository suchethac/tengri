# SPDX-License-Identifier: BSD-3-Clause
"""Module-scope numeric tables: host-side at import, device-side per trace.

A constant written as ``jnp.array([...])`` at module scope is a device buffer
allocated while the module imports, so its dtype is fixed by the x64 state at
*import* time. That had two measured consequences (#2271):

* On a backend with no float64 (jax-mps / MLX on Apple GPU) the allocation
  itself raises and ``import tengri`` fails before any model is built.
* With ``JAX_ENABLE_X64=0`` the constants are float32 for the life of the
  process, and every float64 reference computed later (the whole pytest suite,
  which forces x64 back on) is silently contaminated by them.

A plain numpy table at module scope fixes the allocation but not the dtype: JAX
(measured on 0.11 and 0.12.1) memoizes a numpy object's device conversion by
object identity, with the dtype of its first conversion. The same module-level
array reused across traces under a different x64 state comes back with the old
dtype: loudly (an MLIR verifier error at ``broadcast_in_dim``) when it meets a
tracer in an operator, and silently from ``jnp.take`` / indexing. An explicit
dtype at the conversion is what breaks the memo, and ``__jax_array__`` cannot
do it implicitly: JAX refuses the protocol for jit arguments.

So the contract has two halves, both mechanical:

* :func:`host_array` at module scope: a plain, C-contiguous float64 numpy
  array. No device buffer exists until a trace asks for one. C-contiguous
  because jax-mps refuses a negative host stride at ``device_put`` (a flipped
  view; measured on the SKIRTOR cubes).
* :func:`device_table` at every use inside JAX code: the device copy in the
  canonical dtype of the current trace, made fresh at that use. Host-side
  uses (``np.asarray``, ``len``, ``.shape``) read the table directly.

``tools/check_host_tables.py`` enforces the second half; the census in
``tests/regression/precision/test_no_float64_constants_under_f32.py`` the first.
"""

from __future__ import annotations

import functools
import inspect
import weakref
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "cache_per_float_dtype",
    "device_table",
    "host_array",
    "model_per_precision",
    "process_float_dtype",
]


def host_array(values, dtype=np.float64) -> np.ndarray:
    """A module-scope table on the host: plain numpy, C-contiguous, no device buffer.

    Parameters
    ----------
    values : array_like
        The table. Any shape, including 0-d for a scalar that must stay
        strongly typed on the device (see :func:`device_table`).
    dtype : numpy dtype, optional
        Host dtype of the stored copy. Keep ``np.float64`` for physical tables
        so a float64 trace sees the full-precision values; a float32 trace
        rounds at :func:`device_table`.

    Returns
    -------
    ndarray
        The table, C-contiguous, owning its memory, with the rank of ``values``.
    """
    arr = np.array(values, dtype=dtype, copy=True)
    # np.ascontiguousarray promotes a 0-d array to shape (1,); a 0-d copy is
    # already contiguous and must stay a scalar (it enters jnp.stack calls).
    return arr if arr.ndim == 0 else np.ascontiguousarray(arr)


def device_table(table) -> jnp.ndarray:
    """The device copy of a host table in the canonical dtype of the current trace.

    Call it at the point of use inside JAX code, never at module scope. The
    dtype is passed explicitly so JAX's identity-keyed conversion memo cannot
    hand back a copy made under the other x64 state. A 0-d table becomes a
    strongly typed device scalar, which promotes a float32 operand to the
    process dtype exactly as the 0-d ``jnp`` constants it replaces did.

    Parameters
    ----------
    table : ndarray, list, tuple or scalar
        A :func:`host_array` or any numpy array; a list, tuple, Python scalar or
        numpy scalar is converted to a temporary numpy array first. A concrete
        device array is cast to the canonical dtype; a tracer passes through.

    Returns
    -------
    ndarray
        Device array of the same shape; ``float64`` under x64, ``float32``
        otherwise (integer tables keep their canonical integer width).
    """
    if isinstance(table, jax.core.Tracer):
        # A tracer's dtype is already the trace's. Never cached: a cached tracer leaks.
        return jnp.asarray(table)
    if not isinstance(table, np.ndarray) and not hasattr(table, "dtype"):
        # A list, tuple or Python scalar: a temporary host array, never memoized.
        temporary = np.asarray(table)
        return jnp.asarray(temporary, dtype=jax.dtypes.canonicalize_dtype(temporary.dtype))
    dtype = jax.dtypes.canonicalize_dtype(table.dtype)
    if isinstance(table, np.ndarray):
        return _memoized_device_copy(table, dtype)
    # A concrete device array made under the other x64 state: cast it, never cache it.
    return jnp.asarray(table, dtype=dtype)


# id(host table) -> (weakref to that table, {canonical dtype: device array}). The
# weakref callback removes the entry when the table is collected, so a recycled id
# never returns another table's copy. One device constant per table per dtype keeps
# a jaxpr from counting the same table twice.
_DEVICE_MEMO: dict[int, tuple[weakref.ref, dict]] = {}


def _memoized_device_copy(table: np.ndarray, dtype) -> jax.Array:
    """The device copy of a numpy table in ``dtype``, made once per table and dtype."""
    key = id(table)
    entry = _DEVICE_MEMO.get(key)
    if entry is None or entry[0]() is not table:

        def _evict(ref: weakref.ref, key: int = key) -> None:
            current = _DEVICE_MEMO.get(key)
            if current is not None and current[0] is ref:
                del _DEVICE_MEMO[key]

        entry = (weakref.ref(table, _evict), {})
        _DEVICE_MEMO[key] = entry
    per_dtype = entry[1]
    if dtype not in per_dtype:
        # Under a trace jnp.asarray stages a tracer; a cached tracer leaks (#1462).
        with jax.ensure_compile_time_eval():
            per_dtype[dtype] = jnp.asarray(table, dtype=dtype)
    return per_dtype[dtype]


def process_float_dtype() -> np.dtype:
    """The process's floating dtype: float64 under x64, float32 otherwise.

    The one spelling of "which precision mode is JAX in" for the template loaders and
    the host-side tables they build (:func:`cache_per_float_dtype`, the torus library's
    ``loaded_template`` and ``_torus_inclination.anisotropy_values``). A kernel reads the
    dtype of its own wavelength array instead, which is what it evaluates in.

    Returns
    -------
    numpy.dtype
        ``float64`` or ``float32``.
    """
    return np.dtype(jax.dtypes.canonicalize_dtype(float))


def cache_per_float_dtype(loader: Callable) -> Callable:
    """Cache a grid loader once per process float dtype (float64 under x64, else float32).

    A loader that stores its template float32-safe (``float32_safe_template`` at the
    process dtype) builds a different table in each precision mode, so a cache keyed on the
    path alone hands one mode's table to the other: the raw table to a float32 forward
    that threads it through ``jit`` (where the cast flushes it to zero), or the rescaled
    table to a float64 forward. The key carries the dtype, as the SKIRTOR loaders do
    (#2275).

    Parameters
    ----------
    loader : callable
        The loader, with hashable arguments.

    Returns
    -------
    callable
        The cached loader, with ``cache_clear``, ``cache_info`` and ``__wrapped__`` (the
        uncached loader). Arguments may be passed by position or keyword: they are bound to
        the loader's signature first, so ``load(path)`` and ``load(grid_path=path)`` share
        one entry.
    """
    signature = inspect.signature(loader)

    @functools.cache
    def _for_dtype(float_dtype_name: str, args: tuple, kwargs: tuple):
        return loader(*args, **dict(kwargs))

    @functools.wraps(loader)
    def cached(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = tuple(sorted(bound.kwargs.items()))
        return _for_dtype(process_float_dtype().name, bound.args, key)

    cached.cache_clear = _for_dtype.cache_clear
    cached.cache_info = _for_dtype.cache_info
    return cached


def model_per_precision(factory: Callable) -> Callable:
    """Decorate a template factory so its model holds one set of arrays per precision.

    A factory reads a grid and returns a model function that closes over the device
    arrays. A registry keeps that function for the life of the process, so without
    this decorator every later model evaluates arrays of the precision that was active
    at the first call (#3095).

    Parameters
    ----------
    factory : callable
        ``factory(*args, **kwargs) -> model``. It must return the same model for the
        same arguments, because it runs once more for each further precision.

    Returns
    -------
    callable
        A factory with the same signature. Its model calls the one built under the
        current x64 state, and keeps the name, the docstring and the attributes of
        the first one.

    Notes
    -----
    **JIT-compatible**: yes. The build for a further precision runs under
    :func:`jax.ensure_compile_time_eval`, so no tracer is kept. The first build runs in
    the caller's context.
    """

    @functools.wraps(factory)
    def build(*factory_args, **factory_kwargs):
        # Not under ensure_compile_time_eval: a caller may pass traced templates.
        first = factory(*factory_args, **factory_kwargs)
        models = {bool(jax.config.jax_enable_x64): first}

        @functools.wraps(first)
        def model(*args, **kwargs):
            x64 = bool(jax.config.jax_enable_x64)
            if x64 not in models:
                with jax.ensure_compile_time_eval():
                    models[x64] = factory(*factory_args, **factory_kwargs)
            return models[x64](*args, **kwargs)

        return model

    return build
