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


def derivatives(fn: Callable, x, *args):
    """Value, gradient and symmetrized Hessian of ``fn(x, *args)`` at ``x``.

    Parameters
    ----------
    fn : callable
        ``fn(x, *args) -> scalar``, JAX-traceable. Only ``x`` is differentiated.
    x : array_like, shape (n_dim,)
        Point at which to evaluate.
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
    JIT/vmap-safe. One forward-over-reverse pass: the reverse pass gives the gradient,
    and ``jacfwd`` of it gives the Hessian and returns the value and gradient as
    auxiliary outputs. A non-finite entry is returned as it is; the eager caller
    applies :func:`require_finite_derivatives`.
    """

    def grad_with_aux(v):
        value, grad = jax.value_and_grad(fn)(v, *args)
        return grad, (value, grad)

    hess, (value, grad) = jax.jacfwd(grad_with_aux, has_aux=True)(jnp.asarray(x))
    return value, grad, 0.5 * (hess + hess.T)


def require_finite_derivatives(grad_flat, hessian, unravel_fn) -> None:
    """Refuse a Laplace expansion whose gradient or Hessian is non-finite (#3546).

    The covariance is the inverse Hessian and the evidence its log-determinant, so
    one NaN entry makes every draw and the log-evidence NaN.

    Parameters
    ----------
    grad_flat : array_like, shape (D,)
        Gradient of the loss at the expansion point.
    hessian : array_like, shape (D, D)
        Hessian of the loss at the expansion point.
    unravel_fn : callable
        Maps a flat ``(D,)`` vector to the parameter dict.

    Raises
    ------
    NonFiniteGradientError
        If the gradient or the Hessian has a NaN or infinite entry, naming the
        parameters whose row is affected.
    """
    bad_grad = ~np.isfinite(np.asarray(grad_flat, dtype=float))
    hessian_finite = np.isfinite(np.asarray(hessian, dtype=float))
    # A parameter's own curvature names it; cross terms alone fall back to the rows.
    bad_hessian = ~np.diag(hessian_finite)
    if not bad_hessian.any():
        bad_hessian = ~hessian_finite.all(axis=1)
    if not (bad_grad.any() or bad_hessian.any()):
        return
    which = "gradient" if bad_grad.any() else "Hessian"
    names = nonfinite_parameter_names(bad_grad if bad_grad.any() else bad_hessian, unravel_fn)
    raise NonFiniteGradientError(
        f"Laplace approximation refused: the {which} of the objective with respect to "
        f"{', '.join(repr(name) for name in names)} is non-finite at the expansion point, "
        f"so there is no covariance or evidence to report. Fix the named parameter(s), "
        f"or use a gradient-free method such as method='nss'.",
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
