# SPDX-License-Identifier: BSD-3-Clause
"""Value, gradient and Hessian of a scalar log-density, and the check on them.

Every consumer of curvature (the Laplace expansion, the damped Newton polish, the MAP
stationarity certificate, the preconditioning metric, the curvature pilot of the dense
metric, the predictive amplitude solve) calls :func:`derivatives`, so there is one
second-derivative computation. A non-finite derivative is reported through
:func:`require_finite_derivatives`, which raises
:class:`~tengri.config.exceptions.NonFiniteGradientError` naming the parameters. The
computation is dtype-agnostic: float32 and float64 take the same path.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from tengri.config.exceptions import NonFiniteGradientError

#: Hessian columns evaluated at once [columns]. More at once raises the memory needed to
#: compile and run the program; the values do not depend on it (#3884).
HESSIAN_MIN_BATCH = 4

#: Most sequential batches per Hessian. Above ``HESSIAN_MIN_BATCH * HESSIAN_MAX_PASSES``
#: parameters the batch grows instead, so a field-level fit stays vectorized.
HESSIAN_MAX_PASSES = 16


def _hessian_batch(n_dim: int) -> int:
    """Number of Hessian columns evaluated at once for ``n_dim`` parameters."""
    return min(n_dim, max(HESSIAN_MIN_BATCH, -(-n_dim // HESSIAN_MAX_PASSES)))


def derivatives(fn: Callable, x, *args):
    """Value, gradient and symmetrized Hessian of ``fn(x, *args)`` at ``x``.

    Parameters
    ----------
    fn : callable
        ``fn(x, *args) -> scalar``, JAX-traceable. Only ``x`` is differentiated.
    x : array_like, shape (n_dim,)
        Point at which to evaluate, ``n_dim >= 1``.
    *args : pytree
        Passed through to ``fn``; not differentiated.

    Returns
    -------
    value : jax.Array, scalar
    grad : jax.Array, shape (n_dim,)
    hess : jax.Array, shape (n_dim, n_dim)
        ``(H + H.T) / 2``.

    Notes
    -----
    JIT/vmap-safe. Forward over reverse: the tangent of one ``value_and_grad`` of ``fn``
    along each parameter is a Hessian column, and its primal outputs are the value and
    gradient. A non-finite entry is returned as it is; the eager caller applies
    :func:`require_finite_derivatives`.

    The columns are evaluated a few at a time (:data:`HESSIAN_MIN_BATCH`,
    :data:`HESSIAN_MAX_PASSES`) under ``lax.map``, which bounds the memory. The tangents
    are padded with zero rows to whole batches, so ``fn`` is compiled once; the padding is
    cut away before the Hessian is built.
    """
    x = jnp.asarray(x)
    n_dim = x.shape[0]
    batch = _hessian_batch(n_dim)
    n_passes = -(-n_dim // batch)
    tangents = jnp.eye(n_passes * batch, n_dim, dtype=x.dtype).reshape(n_passes, batch, n_dim)

    def push(tangent):
        return jax.jvp(jax.value_and_grad(lambda v: fn(v, *args)), (x,), (tangent,))

    (values, grads), (_, columns) = jax.lax.map(jax.vmap(push), tangents)
    hess = columns.reshape(n_passes * batch, n_dim)[:n_dim].T
    return values[0, 0], grads[0, 0], 0.5 * (hess + hess.T)


def _by_index(flat):
    """Name the coordinates of a flat vector ``x[i]``: the default ``unravel_fn``."""
    return {f"x[{i}]": flat[i] for i in range(flat.shape[0])}


def require_finite_derivatives(quantities, unravel_fn=_by_index, *, context: str) -> None:
    """Refuse a curvature consumer whose derivatives or expansion point are non-finite.

    The one non-finite check: a NaN entry makes the covariance, the metric and the
    evidence NaN, so it is named here instead of reaching an eigensolver.

    Parameters
    ----------
    quantities : mapping of str to array_like
        What must be finite, by name: ``{"gradient": g, "Hessian": H}``, or
        ``{"expansion point": x}``. A vector is checked entry by entry, a matrix by
        its diagonal, then its rows.
    unravel_fn : callable, optional
        Maps a flat ``(D,)`` vector to the parameter dict; the default names the
        coordinates ``x[i]``.
    context : str
        The consumer and what the caller can do, e.g. ``"Laplace approximation refused
        (...)"``; the first words of the message.

    Raises
    ------
    NonFiniteGradientError
        Naming the quantity and the parameters whose entries or rows are non-finite.
    """
    for which, value in quantities.items():
        finite = np.isfinite(np.asarray(value, dtype=float))
        if finite.ndim == 2:
            # A parameter's own curvature names it; cross terms alone fall back to the rows.
            flagged = ~np.diag(finite)
            flagged = flagged if flagged.any() else ~finite.all(axis=1)
        else:
            flagged = ~finite
        if flagged.any():
            names = nonfinite_parameter_names(flagged, unravel_fn)
            raise NonFiniteGradientError(
                f"{context}: non-finite {which} entries for "
                f"{', '.join(repr(name) for name in names)}.",
                parameters=names,
            )


def nonfinite_parameter_names(nonfinite_flat, unravel_fn: Callable) -> tuple[str, ...]:
    """Names of the parameters that own a flagged coordinate of a flat vector.

    Parameters
    ----------
    nonfinite_flat : array_like of bool, shape (D,)
        True where a derivative with respect to that flat coordinate is non-finite.
    unravel_fn : callable
        Maps a flat ``(D,)`` vector to the parameter dict it was raveled from.

    Returns
    -------
    tuple of str
        Parameter names with at least one flagged coordinate, in dict order.
    """
    flagged = unravel_fn(jnp.asarray(nonfinite_flat, dtype=float))
    return tuple(name for name, value in flagged.items() if bool(jnp.any(value > 0.0)))
