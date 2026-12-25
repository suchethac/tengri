# SPDX-License-Identifier: BSD-3-Clause
"""The multi-chain layer: independent overdispersed starts from one adaptation."""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp

from tengri.inference.owned_programs import jit_owned

#: Start dispersion of the extra chains in units of the adapted posterior standard
#: deviation. Starts that are narrower than the posterior make a cross-chain R-hat a
#: consistency check; two sd apart they are a test. Used where the adaptation provides a
#: metric (its inverse mass matrix estimates the posterior covariance).
OVERDISPERSION = 2.0

#: Start dispersion where no posterior scale is known: the sd of the standardized prior the
#: flat space is built on (iid N(0, 1)), which the posterior only narrows.
PRIOR_SCALE = 1.0

#: Start dispersion of a family with no adapted metric (Barker, MALA) in the raw coordinates,
#: where no posterior scale is known: a step takes it a few posterior widths at best, so a
#: prior-scale start on a sharp posterior never arrives. In whitened coordinates (the dense
#: metric layer) the posterior has unit scale and ``OVERDISPERSION`` applies instead.
UNADAPTED_START_SCALE = 0.1

#: Cap of the isotropic part of the start dispersion in adapted posterior standard
#: deviations: a start farther than this from a sharp posterior (a prior-scale start of 250
#: widths) is a transient no short chain recovers from, which R-hat then reports as
#: non-convergence rather than as the multimodality it was meant to find.
START_CAP = 3.0

#: Momentum draws behind the acceptance estimate of one start in :func:`settle_starts`.
START_PROBE_DRAWS = 8

#: Mean one-step acceptance a start needs in :func:`settle_starts`. The shared step size is
#: tuned to 0.8-0.9 near the posterior; a chain accepting nothing never leaves its start.
START_PROBE_ACCEPT = 0.5

#: Offset halvings before :func:`settle_starts` gives up on a start and returns the center.
START_PROBE_HALVINGS = 10


def jittered_starts(base, warmup_key, n_chains, chain_jitter):
    """Return ``n_chains`` independent overdispersed starts around ``base``.

    Parameters
    ----------
    base : ndarray, shape (D,)
        The position every chain is offset from.
    warmup_key : PRNGKey
        Key of the adaptation; the offsets are folded off it, independent of the chains'
        own sampling keys.
    n_chains : int (static)
        Number of starts.
    chain_jitter : float or ndarray
        Standard deviation of each offset: a scalar, a per-coordinate vector, shape (D,), or
        a lower-triangular factor, shape (D, D), of the offset covariance.

    Returns
    -------
    ndarray, shape (n_chains, D)
        ``base + chain_jitter * z`` (``z`` standard normal, one row per chain), with the
        vector or factor applied coordinate-wise or as a matrix.
    """
    chain_init_key = jax.random.fold_in(warmup_key, 0xC4A15)
    z = jax.random.normal(chain_init_key, (n_chains, base.shape[0]), dtype=base.dtype)
    scale = jnp.asarray(chain_jitter)
    if scale.ndim == 2:
        return base[None, :] + z @ scale.T
    return base[None, :] + scale * z


def start_scale(inverse_mass_matrix, chain_jitter, factor=OVERDISPERSION):
    """Return the start dispersion of the extra chains.

    The start covariance is ``factor^2 Sigma + diag(s^2)`` with ``Sigma`` the adaptation's
    estimate of the posterior covariance and ``s = min(chain_jitter, START_CAP sd)`` per
    coordinate: at least ``factor`` posterior standard deviations everywhere, and up to the
    prior's scale (``chain_jitter``) where the posterior is not much narrower, so that two
    modes a few widths apart but inside the prior are both visited.

    Parameters
    ----------
    inverse_mass_matrix : ndarray, shape (D,) or (D, D), or None
        The adaptation's estimate of the posterior covariance, diagonal or dense.
    chain_jitter : float
        Isotropic scale: the whole dispersion when the adaptation has no metric.
    factor : float
        Multiple of the posterior standard deviation.

    Returns
    -------
    float or ndarray
        ``chain_jitter`` without a metric; else the per-coordinate sd, shape (D,), or the
        lower Cholesky factor, shape (D, D), of the start covariance.
    """
    if inverse_mass_matrix is None:
        return chain_jitter
    if hasattr(inverse_mass_matrix, "U"):
        # A low-rank metric diag(s)(I + U(L - I)U^T)diag(s): its diagonal is the start sd.
        variance = inverse_mass_matrix.sigma**2 * (
            1.0 + (inverse_mass_matrix.U**2) @ (inverse_mass_matrix.lam - 1.0)
        )
        return start_scale(variance, chain_jitter, factor)
    if not hasattr(inverse_mass_matrix, "ndim"):
        return chain_jitter
    if inverse_mass_matrix.ndim == 1:
        iso = jnp.minimum(chain_jitter, START_CAP * jnp.sqrt(inverse_mass_matrix))
        return jnp.sqrt(factor**2 * inverse_mass_matrix + iso**2)
    sd = jnp.sqrt(jnp.diag(inverse_mass_matrix))
    iso = jnp.minimum(chain_jitter, START_CAP * sd)
    return jnp.linalg.cholesky(factor**2 * inverse_mass_matrix + jnp.diag(iso**2))


@jit_owned(0)
def settle_starts(log_density, data_args, center, starts, key, step_size, inverse_mass_matrix):
    """Pull each start toward the center until the shared step size can move a chain from it.

    One step size, adapted near the posterior, drives every chain. An overdispersed start can
    sit where the density is so much steeper that each step from it is rejected, and the chain
    then never moves. Each start is probed with one leapfrog step from
    ``START_PROBE_DRAWS`` momenta; while the mean acceptance is below ``START_PROBE_ACCEPT``
    its offset from ``center`` is halved.

    Parameters
    ----------
    log_density : callable (static)
        ``log_density(position, data_args) -> float``.
    data_args : pytree
        Data the log density is evaluated on.
    center : ndarray, shape (D,)
        The position the starts are offset from.
    starts : ndarray, shape (n_chains, D)
        Proposed start positions.
    key : PRNGKey
        Key of the probe momenta, folded per chain.
    step_size : float
        The adapted step size every chain samples with.
    inverse_mass_matrix : ndarray, shape (D,) or (D, D)
        The adapted metric every chain samples with.

    Returns
    -------
    ndarray, shape (n_chains, D)
        The starts. One that passes its first probe is returned unchanged; one that still
        fails after ``START_PROBE_HALVINGS`` halvings is ``center``.
    """
    from blackjax.mcmc.integrators import IntegratorState, velocity_verlet
    from blackjax.mcmc.metrics import default_metric

    metric = default_metric(inverse_mass_matrix)
    grad_fn = jax.value_and_grad(lambda x: log_density(x, data_args))
    leapfrog = velocity_verlet(lambda x: log_density(x, data_args), metric.kinetic_energy)

    def acceptance(position, chain_key):
        logp, grad = grad_fn(position)

        def one(draw_key):
            momentum = cast(jax.Array, metric.sample_momentum(draw_key, position))
            old = IntegratorState(position, momentum, logp, grad)
            new = leapfrog(old, step_size)
            gain = (new.logdensity - metric.kinetic_energy(new.momentum)) - (
                logp - metric.kinetic_energy(momentum)
            )
            return jnp.where(jnp.isnan(gain), 0.0, jnp.exp(jnp.minimum(gain, 0.0)))

        # One gradient at a time: the probe must not need more memory than the chains do.
        accepted = jax.lax.map(one, jax.random.split(chain_key, START_PROBE_DRAWS)).mean()
        return jnp.isfinite(logp) & (accepted >= START_PROBE_ACCEPT)

    def settle(args):
        index, start = args
        chain_key = jax.random.fold_in(key, index)

        def halve(state):
            position, _, n = state
            position = center + 0.5 * (position - center)
            return position, acceptance(position, chain_key), n + 1

        position, passed, _ = jax.lax.while_loop(
            lambda state: ~state[1] & (state[2] < START_PROBE_HALVINGS),
            halve,
            (start, acceptance(start, chain_key), 0),
        )
        return jnp.where(passed, position, center)

    return jax.lax.map(settle, (jnp.arange(starts.shape[0]), starts))


def run_jittered_chains(sample_body, init_state, starts, chain_keys):
    """Sample one chain per start with one adapted kernel.

    Parameters
    ----------
    sample_body : callable
        ``sample_body(state, keys) -> Draw`` for one chain.
    init_state : callable
        ``init_state(position) -> state`` of one chain.
    starts : ndarray, shape (n_chains, D)
        Chain start positions.
    chain_keys : ndarray, shape (n_chains, n_iter, 2)
        One key stream per chain.

    Returns
    -------
    Draw
        Sampling outputs with a leading ``n_chains`` axis.
    """
    states = jax.vmap(init_state)(starts)
    return jax.vmap(sample_body)(states, chain_keys)
