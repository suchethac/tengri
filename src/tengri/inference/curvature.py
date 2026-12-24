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


def derivatives(fn: Callable, x, *args, tangent_batch: int | None = None):
    """Value, gradient and symmetrized Hessian of ``fn(x, *args)`` at ``x``.

    Parameters
    ----------
    fn : callable
        ``fn(x, *args) -> scalar``, JAX-traceable. Only ``x`` is differentiated.
    x : array_like, shape (n_dim,)
        Point at which to evaluate.
    *args : pytree
        Passed through to ``fn``; not differentiated.
    tangent_batch : int | None, optional
        Number of Hessian columns evaluated at once; ``None`` (default) is the full
        vmap of ``jax.jacfwd``. A smaller number lowers the peak memory of the compiled
        program and leaves the values unchanged.

    Returns
    -------
    value : jax.Array, scalar
    grad : jax.Array, shape (n_dim,)
    hess : jax.Array, shape (n_dim, n_dim)
        ``(H + H.T) / 2``.

    Notes
    -----
    JIT/vmap-safe. One forward-over-reverse pass: the reverse pass gives the gradient,
    and ``jacfwd`` of it gives the Hessian and returns the value and gradient as
    auxiliary outputs. A non-finite entry is returned as it is; the eager caller
    applies :func:`require_finite_derivatives`.

    With ``tangent_batch`` set, ``fn`` is compiled once: one ``value_and_grad`` of
    ``fn`` is reused under ``vmap`` and ``lax.map`` for every tangent batch. The
    tangent matrix is padded to a multiple of ``tangent_batch`` so every batch has
    the same shape; the added rows are zero tangents and are cut away before the
    Hessian is built.
    """

    if tangent_batch is None:

        def grad_with_aux(v):
            value, grad = jax.value_and_grad(fn)(v, *args)
            return grad, (value, grad)

        hess, (value, grad) = jax.jacfwd(grad_with_aux, has_aux=True)(jnp.asarray(x))
        return value, grad, 0.5 * (hess + hess.T)

    x_arr = jnp.asarray(x)
    n_dim = x_arr.shape[0]
    n_padded = -(-n_dim // tangent_batch) * tangent_batch
    tangents = jnp.eye(n_padded, n_dim, dtype=x_arr.dtype).reshape(
        n_padded // tangent_batch, tangent_batch, n_dim
    )

    def push(tangent):
        return jax.jvp(jax.value_and_grad(lambda v: fn(v, *args)), (x_arr,), (tangent,))

    (values, grads), (_, hess_cols) = jax.lax.map(jax.vmap(push), tangents)
    hess = hess_cols.reshape(n_padded, n_dim)[:n_dim].T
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
