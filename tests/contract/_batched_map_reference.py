# SPDX-License-Identifier: BSD-3-Clause
"""Per-galaxy reference for the batched MAP driver: a plain Python loop, one galaxy at a time."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from tengri.inference.batched_spectro import (
    _free_latent_names,
    _latent_spec,
    _prepare_template,
    batched_neg_log_posterior,
    init_unbounded_batch,
)
from tengri.parameters.group_transforms import publish_physical

#: Documented defaults of ``fit_spectra_map_vmap``, written out so a changed default fails.
_SEED = 0
_LEARNING_RATE = 0.05
_GTOL = 1e-5


def _adam(loss, xi, n_steps):
    """Take ``n_steps`` Adam updates from ``xi``."""
    optimizer = optax.adam(_LEARNING_RATE)

    @jax.jit
    def step(xi, state):
        updates, state = optimizer.update(jax.grad(loss)(xi), state, xi)
        return optax.apply_updates(xi, updates), state

    state = optimizer.init(xi)
    for _ in range(n_steps):
        xi, state = step(xi, state)
    return xi


def _lbfgs(loss, xi, n_steps):
    """Take at most ``n_steps`` L-BFGS updates, stopping at the gradient tolerance."""
    optimizer = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(loss)

    @jax.jit
    def step(xi, state):
        value, grad = value_and_grad(xi, state=state)
        updates, state = optimizer.update(grad, state, xi, value=value, grad=grad, value_fn=loss)
        return optax.apply_updates(xi, updates), state

    gradient = jax.jit(jax.grad(loss))
    state = optimizer.init(xi)
    for _ in range(n_steps):
        if max(float(jnp.max(jnp.abs(g))) for g in jax.tree.leaves(gradient(xi))) < _GTOL:
            break
        xi, state = step(xi, state)
    return xi


def per_galaxy_map(model, batches, *, optimizer, n_steps):
    """MAP parameters and objective of every galaxy of a one-bucket catalog.

    Parameters
    ----------
    model : SEDModel
        The template model.
    batches : list
        Output of ``build_spectro_batches`` holding a single bucket.
    optimizer : {"lbfgs", "adam"}
        Which update rule to loop over.
    n_steps : int
        Number of updates (the maximum, for L-BFGS).

    Returns
    -------
    params : dict of str to ndarray, shape (n_galaxies,)
        Physical value of every fitted parameter.
    nlp : ndarray, shape (n_galaxies,)
        Negative log-posterior at those parameters [nats].
    """
    [(spec, batch, _index)] = batches
    n_galaxies = batch.z.shape[0]
    [key] = jax.random.split(jax.random.PRNGKey(_SEED), 1)
    starts = init_unbounded_batch(model, n_galaxies, key)
    nlp = batched_neg_log_posterior(model, spec, threaded=_prepare_template(model))
    latents = _latent_spec(model)
    run = {"adam": _adam, "lbfgs": _lbfgs}[optimizer]

    fits, values = [], []
    for i in range(n_galaxies):
        obs = batch.galaxy(i)

        def loss(xi, obs=obs):
            return nlp(xi, obs)

        xi = run(loss, {name: start[i] for name, start in starts.items()}, n_steps)
        physical = {
            name: latents.get_distribution(name).unstandardize(xi[name])
            for name in _free_latent_names(model)
        }
        fits.append(publish_physical(physical, model.spec))
        values.append(float(loss(xi)))
    params = {name: np.array([float(fit[name]) for fit in fits]) for name in fits[0]}
    return params, np.array(values)
